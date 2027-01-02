#!/usr/bin/env python3
"""Phase 3C T0-B frozen checkpoint diagnostics: T1 late-stage gradients + T2 WM validity (GPU --execute only).

Dry-run (default) prints the exact plan for all 8 frozen checkpoints and exits 0 (CPU-safe).
With ``--execute``, evaluates each of the 8 frozen checkpoints sequentially in its own clean
subprocess (logged to ``artifacts/phase3c/budget_ledger.json``) on the 8 saved Train-8-only
snapshot batches of its seed group (4 from_B + 4 from_Dp, identical on-disk tensors).

Zero-mutation guarantees: no optimizer step, no normalizer update, no z-stat update; disk and
in-memory tensor states are verified bitwise unchanged before/after; B-D never gets a dummy
auxiliary head.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import budget_ledger_p3c as BL  # noqa: E402
import p3c_common as C  # noqa: E402

RESULT_SCHEMA = "phase3c_frozen_diag_result_v1"
PHYS_METRICS = ["pelvis_pos_l2_m", "pelvis_rot_l2_rad", "lin_vel_l2_mps", "ang_vel_l2_radps", "joint_q_mae_rad", "joint_qd_mae_radps"]


def _state_tensors(r: Any) -> dict[str, Any]:
    mods = [("ac", r.ac), ("depth_enc", r.depth_enc), ("pol_norm", r.pol_norm), ("wm", r.wm), ("latent_dec", r.latent_dec), ("height_head", r.height_head), ("critic", r.critic)]
    d = C.collect_module_tensors(mods)
    d.update(C.collect_muon_adam_optimizer_tensors(r.opt_wm, "opt_wm"))
    d.update(C.collect_muon_adam_optimizer_tensors(r.opt_pi, "opt_pi"))
    d.update(C.collect_muon_adam_optimizer_tensors(r.opt_v, "opt_v"))
    d.update(C.collect_xi_tensors(r))
    return d


def _forbid_factory(name: str):
    def _raise(*_a: Any, **_k: Any) -> None:
        raise RuntimeError(f"Phase 3C zero-mutation tripwire fired: {name}")

    return _raise


def _install_guards(r: Any) -> dict[str, Any]:
    saved = {}
    targets = [
        (r.pol_norm, "update", "pol_norm.update"),
        (r.wm.in_norm, "update", "wm.in_norm.update"),
        (r.wm, "update_z_stats", "wm.update_z_stats"),
        (r.opt_wm, "step", "opt_wm.step"),
        (r.opt_wm, "zero_grad", "opt_wm.zero_grad"),
    ]
    for obj, fname, key in targets:
        target = getattr(obj, fname)
        saved[key] = (obj, fname, target)
        setattr(obj, fname, _forbid_factory(key))
    return saved


def _restore_guards(saved: dict[str, Any]) -> None:
    for obj, fname, target in saved.values():
        setattr(obj, fname, target)


def _cat(grads: list[Any], indices: list[int]) -> Any:
    import torch

    parts = []
    for i in indices:
        g = grads[i]
        if g is None:
            raise RuntimeError(f"expected non-None encoder gradient at slot {i}")
        parts.append(g.detach().reshape(-1).double())
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float64)


def _l2(v: Any) -> float:
    return float(v.detach().double().norm().item()) if v.numel() else 0.0


def _ratio(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b <= 0.0 or not math.isfinite(a) or not math.isfinite(b):
        return None
    return float(a / b)


def _cos(a: Any, b: Any) -> float | None:
    return C.vec_cos(a, b)


def _sign_stats(a: Any, b: Any) -> dict[str, Any]:
    import torch

    nz = (a != 0) & (b != 0)
    prod = a * b
    pos = int(((prod > 0) & nz).sum().item())
    neg = int(((prod < 0) & nz).sum().item())
    nzero = int((~nz).sum().item())
    n_nz = pos + neg
    return {
        "sign_positive_count": pos,
        "sign_negative_count": neg,
        "sign_zero_count": nzero,
        "nonzero_count": n_nz,
        "sign_agreement_frac": (float(pos) / float(n_nz)) if n_nz > 0 else None,
        "sign_positive_frac_nonzero": (float(pos) / float(n_nz)) if n_nz > 0 else None,
        "sign_negative_frac_nonzero": (float(neg) / float(n_nz)) if n_nz > 0 else None,
    }


def _grad_norms_summary(grad_tuple: tuple[Any, ...], group_of: list[str], module_names: list[str]) -> dict[str, Any]:
    sums = {m: 0.0 for m in module_names}
    counts = {m: 0 for m in module_names}
    none_count = 0
    present = 0
    finite = True
    for g, mod in zip(grad_tuple, group_of):
        if g is None:
            none_count += 1
            continue
        present += 1
        gd = g.detach()
        if not bool(gd.isfinite().all().item()):
            finite = False
        val = float(gd.double().pow(2).sum().item())
        sums[mod] = sums.get(mod, 0.0) + val
        counts[mod] = counts.get(mod, 0) + 1
    by_module = {m: (math.sqrt(sums[m]) if counts.get(m, 0) > 0 else None) for m in module_names}
    global_l2 = math.sqrt(sum(sums.values())) if present > 0 else 0.0
    return {"global_l2": float(global_l2), "by_module": by_module, "none_slots": int(none_count), "present_slots": int(present), "all_none": bool(present == 0), "all_finite": bool(finite)}


def _norms_by_group(grads: list[Any], groups: dict[str, list[int]]) -> dict[str, float]:
    return {name: _l2(_cat(grads, idxs)) for name, idxs in groups.items()}


def _quantile_per_param_cos(grads_a: list[Any], grads_b: list[Any], names: list[str]) -> tuple[dict[str, float | None], dict[str, Any]]:
    per = {}
    for i, nm in enumerate(names):
        per[nm] = C.vec_cos(grads_a[i].reshape(-1).double(), grads_b[i].reshape(-1).double()) if grads_a[i] is not None and grads_b[i] is not None else None
    return per, C.quantile_stats(list(per.values()))


def _evaluate_batch(r: Any, batch: dict[str, Any], *, is_aux: bool, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import torch
    import torch.nn.functional as F
    from instinct_mj.rl.supermimic.mdp import unflatten_state
    from instinct_mj.rl.supermimic.networks import WorldModel
    from instinct_mj.rl.acp.runner import wm_state_error

    dev = torch.device("cuda:0")
    t_eval = time.time()
    s = batch["s"].to(dev, dtype=torch.float32)
    s1 = batch["s1"].to(dev, dtype=torch.float32)
    a = batch["a"].to(dev, dtype=torch.float32)
    a_prev = batch["a_prev"].to(dev, dtype=torch.float32)
    contact = batch["contact"].to(dev, dtype=torch.float32)
    mask = batch["mask"].to(dev, dtype=torch.float32)
    xi_raw = batch["xi_raw"].to(dev, dtype=torch.float32)
    xi_n = r.mdp.normalize_xi(xi_raw)
    aux_tgt = batch["aux_height_tgt"].to(dev, dtype=torch.float32)
    d0 = C.depth_dequantize(batch["depth0"].to(dev))
    d1 = C.depth_dequantize(batch["depth1"].to(dev))
    rin = C.depth_dequantize(batch["recon_in"].to(dev))
    rtgt = C.depth_dequantize(batch["recon_tgt"].to(dev))

    B, k = s.shape[0], s.shape[1]
    Bz, Br = int(batch["depth1"].shape[0]), int(batch["recon_in"].shape[0])
    lw = float(r.cfg["latent_weight"])
    lrw = float(r.cfg["latent_recon_weight"])
    aw = float(r.cfg["aux_height_weight"])

    # ---------------- T1 forward (exact runner _wm_step_body forward, eager, no update_z_stats) ----------------
    with torch.enable_grad():
        with torch.no_grad():
            z0 = r.encode_depth(d0, amp=True)
            z_tgt = r.encode_depth(d1.flatten(0, 1), amp=True).view(Bz, k, -1)
        S_hat, logits, Z_hat = r._wm_rollout_eager(s, a, a_prev, xi_n, None, None, z0)
        loss, (e_last, bce_runner) = r._wm_err_eager(S_hat, logits, s1, contact, mask)
        m_z = mask[:Bz]
        z_scale = z_tgt.var((0, 1)).mean().clamp(min=1e-6)
        lz = ((Z_hat[:Bz] - z_tgt) ** 2).mean(-1) / z_scale
        latent_loss = (lz * m_z).sum() / m_z.sum().clamp(min=1.0)
        z_recon = r.encode_depth(rin, amp=True)
        recon = (r.latent_dec(z_recon) - rtgt).abs().mean()
        pred_h = None
        aux_loss = None
        if is_aux:
            pred_h = r.height_head(z_recon.float())
            aux_loss = F.smooth_l1_loss((pred_h - aux_tgt) / C.HEIGHT_TARGET_SCALE_M, torch.zeros_like(aux_tgt), beta=0.1, reduction="mean")
        total_no_aux = loss + lw * latent_loss + lrw * recon
        total = total_no_aux + aw * aux_loss if aux_loss is not None else total_no_aux

        wm_params = list(r.wm_params)
        wm_name_by_id = {}
        for mname, mod in [("wm", r.wm), ("depth_enc", r.depth_enc), ("latent_dec", r.latent_dec), ("height_head", r.height_head)]:
            if mod is None:
                continue
            for nm, p in mod.named_parameters():
                wm_name_by_id[id(p)] = f"{mname}.{nm}"
        group_of = []
        param_names = []
        for p in wm_params:
            if id(p) not in wm_name_by_id:
                raise RuntimeError("wm_params contains a parameter outside wm_modules")
            full = wm_name_by_id[id(p)]
            group_of.append(full.split(".", 1)[0])
            param_names.append(full)
        module_names = ["wm", "depth_enc", "latent_dec"] + (["height_head"] if r.height_head is not None else [])
        enc_param_id_order = [id(p) for p in r.depth_enc.parameters()]
        enc_slots = [i for i, p in enumerate(wm_params) if id(p) in set(enc_param_id_order)]
        if len(enc_slots) != 8:
            raise RuntimeError(f"enc_slots count {len(enc_slots)} != 8")
        enc_names = [param_names[i].split(".", 1)[1] for i in enc_slots]
        expected_enc_names = [n for n, _ in r.depth_enc.named_parameters()]
        if enc_names != expected_enc_names:
            raise RuntimeError(f"depth_enc parameter order mismatch: {enc_names} vs {expected_enc_names}")
        conv_idx = [i for i, nm in enumerate(enc_names) if nm.startswith("conv")]
        mlp_idx = [i for i, nm in enumerate(enc_names) if nm.startswith("head")]
        if len(conv_idx) != 4 or len(mlp_idx) != 4:
            raise RuntimeError(f"unexpected conv/mlp enc split: {conv_idx} / {mlp_idx}")
        groups = {"total": list(range(8)), "conv": conv_idx, "mlp": mlp_idx}
        enc_params_list = [wm_params[i] for i in enc_slots]

        def _grad(loss_obj: Any, retain: bool) -> tuple[Any, ...]:
            return torch.autograd.grad(loss_obj, wm_params, retain_graph=retain, allow_unused=True, create_graph=False)

        g_dyn = _grad(loss, True)
        dyn_sum = _grad_norms_summary(g_dyn, group_of, module_names)
        dyn_enc_none_count = sum(1 for i in enc_slots if g_dyn[i] is None)
        dyn_enc_none = dyn_enc_none_count == len(enc_slots)
        del g_dyn
        g_dyn_enc_direct = torch.autograd.grad(loss, enc_params_list, retain_graph=True, allow_unused=True, create_graph=False)
        dyn_enc_direct_all_none = all(g is None for g in g_dyn_enc_direct)
        dyn_enc_direct_none_count = sum(1 for g in g_dyn_enc_direct if g is None)
        del g_dyn_enc_direct
        g_bce = _grad(bce_runner, True)
        bce_sum = _grad_norms_summary(g_bce, group_of, module_names)
        del g_bce
        g_lat = _grad(latent_loss, True)
        lat_sum = _grad_norms_summary(g_lat, group_of, module_names)
        lat_enc_none_count = sum(1 for i in enc_slots if g_lat[i] is None)
        lat_enc_none = lat_enc_none_count == len(enc_slots)
        del g_lat
        g_lat_enc_direct = torch.autograd.grad(latent_loss, enc_params_list, retain_graph=True, allow_unused=True, create_graph=False)
        lat_enc_direct_all_none = all(g is None for g in g_lat_enc_direct)
        lat_enc_direct_none_count = sum(1 for g in g_lat_enc_direct if g is None)
        del g_lat_enc_direct
        if not (dyn_enc_direct_all_none and lat_enc_direct_all_none):
            raise RuntimeError("encoder must have exactly zero (None) autograd gradient for wm_dynamics_loss and latent_loss (z0/z_tgt detached)")
        g_rec = _grad(recon, True)
        rec_sum = _grad_norms_summary(g_rec, group_of, module_names)
        g_enc_rec_unw = [g_rec[i].detach() if g_rec[i] is not None else None for i in enc_slots]
        del g_rec
        g_enc_aux_unw = None
        aux_sum = None
        if is_aux:
            g_aux = _grad(aux_loss, True)
            aux_sum = _grad_norms_summary(g_aux, group_of, module_names)
            g_enc_aux_unw = [g_aux[i].detach() if g_aux[i] is not None else None for i in enc_slots]
            del g_aux
        if is_aux:
            g_tna = _grad(total_no_aux, True)
            tna_sum = _grad_norms_summary(g_tna, group_of, module_names)
            g_enc_tna = [g_tna[i].detach() if g_tna[i] is not None else None for i in enc_slots]
            del g_tna
            g_tot = _grad(total, False)
            tot_sum = _grad_norms_summary(g_tot, group_of, module_names)
            g_enc_tot = [g_tot[i].detach() if g_tot[i] is not None else None for i in enc_slots]
            del g_tot
        else:
            g_tot = _grad(total_no_aux, False)
            tot_sum = _grad_norms_summary(g_tot, group_of, module_names)
            tna_sum = tot_sum
            g_enc_tot = [g_tot[i].detach() if g_tot[i] is not None else None for i in enc_slots]
            g_enc_tna = g_enc_tot
            del g_tot

    for label, sm in (("wm_dyn", dyn_sum), ("bce", bce_sum), ("latent", lat_sum), ("recon", rec_sum), ("total", tot_sum), ("total_no_aux", tna_sum)):
        if not sm["all_finite"]:
            raise FloatingPointError(f"non-finite gradient summary in {label}")
    for label, gl in (("recon", g_enc_rec_unw), ("total", g_enc_tot), ("total_no_aux", g_enc_tna), ("aux", g_enc_aux_unw)):
        if gl is not None and any(g is None for g in gl):
            raise RuntimeError(f"expected non-None encoder gradient for {label}")

    rec_w = [(lrw * g) for g in g_enc_rec_unw]
    if is_aux:
        aux_w = [(aw * g) for g in g_enc_aux_unw]
        w_equal = all(bool(torch.equal(a_, b_)) for a_, b_ in zip(aux_w, g_enc_aux_unw)) if abs(aw - 1.0) < 1e-12 else None
    else:
        aux_w = None
        w_equal = None
    rec_w_equal = all(bool(torch.equal(a_, b_)) for a_, b_ in zip(rec_w, g_enc_rec_unw)) if abs(lrw - 1.0) < 1e-12 else None

    g_recon_report = {
        "latent_recon_weight": lrw,
        "unweighted": _norms_by_group(g_enc_rec_unw, groups),
        "weighted": _norms_by_group(rec_w, groups),
        "weighted_equals_unweighted_at_weight_1": bool(rec_w_equal) if rec_w_equal is not None else None,
    }
    g_aux_report = None
    R_raw = None
    cos_aux_recon = None
    if is_aux:
        g_aux_report = {
            "aux_height_weight": aw,
            "unweighted": _norms_by_group(g_enc_aux_unw, groups),
            "weighted": _norms_by_group(aux_w, groups),
            "weighted_equals_unweighted_at_weight_1": bool(w_equal) if w_equal is not None else None,
        }
        rec_w_n = _norms_by_group(rec_w, groups)
        aux_w_n = _norms_by_group(aux_w, groups)
        R_raw = {gname: _ratio(aux_w_n[gname], rec_w_n[gname]) for gname in ("total", "conv", "mlp")}
        rec_vecs = {gname: _cat(rec_w, idxs) for gname, idxs in groups.items()}
        aux_vecs = {gname: _cat(aux_w, idxs) for gname, idxs in groups.items()}
        per_param_cos, pp_stats = _quantile_per_param_cos(rec_w, aux_w, enc_names)
        cos_aux_recon = {
            "total": _cos(rec_vecs["total"], aux_vecs["total"]),
            "conv": _cos(rec_vecs["conv"], aux_vecs["conv"]),
            "mlp": _cos(rec_vecs["mlp"], aux_vecs["mlp"]),
            **_sign_stats(rec_vecs["total"], aux_vecs["total"]),
            "per_param_cos": per_param_cos,
            "per_param_cos_stats": pp_stats,
        }

    # consistency checks: total enc grad == lrw*g_recon + aw*g_aux; total_no_aux enc grad == lrw*g_recon
    cat_rec_w = _cat(rec_w, groups["total"])
    cat_tot = _cat(g_enc_tot, groups["total"])
    cat_tna = _cat(g_enc_tna, groups["total"])
    if is_aux:
        cat_sum = cat_rec_w + _cat(aux_w, groups["total"])
    else:
        cat_sum = cat_rec_w
    sum_diff_max = float((cat_tot - cat_sum).abs().max().item()) if cat_tot.numel() else 0.0
    tna_diff_max = float((cat_tna - cat_rec_w).abs().max().item()) if cat_tna.numel() else 0.0
    norm_ref = max(_l2(cat_sum), 1.0)
    consistency = {
        "total_vs_weighted_sum_max_abs_diff": sum_diff_max,
        "total_vs_weighted_sum_rel": sum_diff_max / norm_ref,
        "total_no_aux_vs_recon_max_abs_diff": tna_diff_max,
        "total_no_aux_vs_recon_rel": tna_diff_max / max(_l2(cat_rec_w), 1.0),
    }
    if consistency["total_vs_weighted_sum_rel"] > 1e-3 or consistency["total_no_aux_vs_recon_rel"] > 1e-3:
        raise RuntimeError(f"encoder gradient linear-combination invariant violated: {consistency}")

    # ---------------- clip context ----------------
    norm_total = float(tot_sum["global_l2"])
    norm_no_aux = float(tna_sum["global_l2"])
    c_clip = 1.0 if norm_total <= 1.0 else 1.0 / norm_total
    c_clip_no_aux = 1.0 if norm_no_aux <= 1.0 else 1.0 / norm_no_aux
    wm_grads = {
        "per_loss": {
            "wm_dynamics_loss": dyn_sum,
            "contact_bce": bce_sum,
            "latent_loss": lat_sum,
            "recon": rec_sum,
            "aux_height_loss": aux_sum,
            "total": tot_sum,
            "total_no_aux": tna_sum,
        },
        "clip": {
            "clip_norm_threshold": 1.0,
            "pre_clip_global_norm_total": norm_total,
            "clip_scale": c_clip,
            "pre_clip_global_norm_total_no_aux": norm_no_aux,
            "clip_scale_no_aux": c_clip_no_aux,
        },
    }

    # ---------------- Adam preconditioning diagnostics (read-only) ----------------
    adam = r.opt_wm.adam
    g0 = adam.param_groups[0]
    betas = tuple(float(x) for x in g0.get("betas", (0.9, 0.999)))
    eps = float(g0.get("eps", 1e-8))
    lr_raw = g0["lr"]
    lr = float(lr_raw.item()) if torch.is_tensor(lr_raw) else float(lr_raw)
    adam_params = list(g0["params"])
    adam_ids = {id(p) for p in adam_params}
    muon_ids: set[int] = set()
    if getattr(r.opt_wm, "muon", None) is not None:
        for g in r.opt_wm.muon.param_groups:
            for p in g["params"]:
                muon_ids.add(id(p))
    enc_in_adam = [id(p) in adam_ids for p in r.depth_enc.parameters()]
    enc_in_muon = [id(p) in muon_ids for p in r.depth_enc.parameters()]
    if not all(enc_in_adam) or any(enc_in_muon):
        raise RuntimeError(f"depth_enc optimizer membership unexpected: adam={enc_in_adam} muon={enc_in_muon}")
    state = adam.state
    m_list, v_list, steps = [], [], []
    for p in r.depth_enc.parameters():
        st = state.get(p)
        if not isinstance(st, dict) or not all(k in st for k in ("step", "exp_avg", "exp_avg_sq")):
            raise RuntimeError("missing saved Adam state for a depth_enc parameter")
        m_, v_, st_ = st["exp_avg"].detach(), st["exp_avg_sq"].detach(), st["step"].detach()
        if tuple(m_.shape) != tuple(p.shape) or tuple(v_.shape) != tuple(p.shape):
            raise RuntimeError("Adam moment shape mismatch for depth_enc parameter")
        if not bool(torch.isfinite(m_).all().item() and torch.isfinite(v_).all().item()):
            raise FloatingPointError("non-finite saved Adam moment on depth_enc")
        steps.append(float(st_.item()))
        m_list.append(m_)
        v_list.append(v_)
    step_uniform = len(set(steps)) == 1
    expected_step = float(spec["iteration"]) * 10.0
    if not step_uniform or abs(steps[0] - expected_step) > 1e-6:
        raise RuntimeError(f"Adam step values {sorted(set(steps))} != [{expected_step}]")
    adam_meta = {
        "param_count": len(adam_params),
        "state_entries": len(state),
        "enc_params_all_in_adam": bool(all(enc_in_adam)),
        "enc_params_in_muon": int(sum(enc_in_muon)),
        "step_values": sorted(set(steps)),
        "step_uniform": bool(step_uniform),
        "expected_step": expected_step,
        "lr": lr,
        "betas": list(betas),
        "eps": eps,
        "weight_decay": float(g0.get("weight_decay", 0.0)),
    }

    def _adam_blocks(grads: list[Any]) -> dict[str, Any]:
        u = C.adam_preconditioned_u(grads, v_list, steps, clip_scale=c_clip, beta2=betas[1], eps=eps)
        delta = C.adam_sim_update_delta(grads, m_list, v_list, steps, lr=lr, beta1=betas[0], beta2=betas[1], eps=eps, clip_scale=c_clip)
        return {
            "u": u,
            "delta": delta,
            "u_norms": _norms_by_group(u, groups),
            "delta_norms": _norms_by_group(delta, groups),
        }

    rec_adam = _adam_blocks(rec_w)
    adam_diag: dict[str, Any] = {
        "opt_wm_adam": adam_meta,
        "clip_scale_used": c_clip,
        "clip_scale_no_aux": c_clip_no_aux,
        "clip_scale_note": "c_clip = min(1, 1/||g_total||_2) with aux for D' (actual run clip context); shared across counterfactual scenarios",
        "clip_semantics": C.ADAM_CLIP_SEMANTICS,
        "delta_theta_recon_only_label": C.ADAM_CLIP_SEMANTICS,
        "delta_theta_aux_only_label": (C.ADAM_CLIP_SEMANTICS if is_aux else None),
        "delta_theta_combined_label": ("combined_gradient_with_shared_clip_scale" if is_aux else None),
        "fixed_clip_counterfactual_note": (
            "Simulated single-term Adam updates (recon_only/aux_only) are fixed-clip counterfactuals: they use the shared "
            "clip_scale c_clip of the combined total gradient without scenario-specific re-clipping. Preregistered ratios "
            "R_adam_precond and delta ratios are computed from these fixed-clip counterfactuals; no bitwise fused-Adam parity is claimed."
        ),
        "u_recon": {f"{gname}_l2": rec_adam["u_norms"][gname] for gname in ("total", "conv", "mlp")},
        "u_aux": None,
        "R_adam_precond": None,
        "cos_u_aux_u_recon": None,
        "delta_theta_recon_only": {f"{gname}_l2": rec_adam["delta_norms"][gname] for gname in ("total", "conv", "mlp")},
        "delta_theta_aux_only": None,
        "delta_theta_combined": None,
        "delta_norm_ratio_aux_over_recon": None,
        "cos_delta_combined_recon": None,
        "cos_delta_combined_aux": None,
        "note": "Read-only simulation from saved opt_wm.adam exp_avg/exp_avg_sq/step; opt_wm is never stepped.",
    }
    if is_aux:
        aux_adam = _adam_blocks(aux_w)
        comb_adam = _adam_blocks(g_enc_tot)
        u_rec_vecs = {gname: _cat(rec_adam["u"], idxs) for gname, idxs in groups.items()}
        u_aux_vecs = {gname: _cat(aux_adam["u"], idxs) for gname, idxs in groups.items()}
        adam_diag["u_aux"] = {f"{gname}_l2": aux_adam["u_norms"][gname] for gname in ("total", "conv", "mlp")}
        adam_diag["R_adam_precond"] = {gname: _ratio(aux_adam["u_norms"][gname], rec_adam["u_norms"][gname]) for gname in ("total", "conv", "mlp")}
        adam_diag["cos_u_aux_u_recon"] = {gname: _cos(u_rec_vecs[gname], u_aux_vecs[gname]) for gname in ("total", "conv", "mlp")}
        adam_diag["delta_theta_aux_only"] = {f"{gname}_l2": aux_adam["delta_norms"][gname] for gname in ("total", "conv", "mlp")}
        adam_diag["delta_theta_combined"] = {f"{gname}_l2": comb_adam["delta_norms"][gname] for gname in ("total", "conv", "mlp")}
        adam_diag["delta_norm_ratio_aux_over_recon"] = {gname: _ratio(aux_adam["delta_norms"][gname], rec_adam["delta_norms"][gname]) for gname in ("total", "conv", "mlp")}
        d_rec_vecs = {gname: _cat(rec_adam["delta"], idxs) for gname, idxs in groups.items()}
        d_aux_vecs = {gname: _cat(aux_adam["delta"], idxs) for gname, idxs in groups.items()}
        d_comb_vecs = {gname: _cat(comb_adam["delta"], idxs) for gname, idxs in groups.items()}
        adam_diag["cos_delta_combined_recon"] = {gname: _cos(d_comb_vecs[gname], d_rec_vecs[gname]) for gname in ("total", "conv", "mlp")}
        adam_diag["cos_delta_combined_aux"] = {gname: _cos(d_comb_vecs[gname], d_aux_vecs[gname]) for gname in ("total", "conv", "mlp")}

    t1 = {
        "batch_name": batch["batch_name"],
        "pool_name": batch["pool_name"],
        "kind": batch["kind"],
        "batch_seed": int(batch["batch_seed"]),
        "losses": {
            "wm_dynamics_loss": float(loss.detach().item()),
            "contact_bce_runner": float(bce_runner.detach().item()),
            "latent_loss": float(latent_loss.detach().item()),
            "latent_k": float(((lz.detach()[:, -1] * m_z[:, -1]).sum() / m_z[:, -1].sum().clamp(min=1.0)).item()),
            "recon_l1": float(recon.detach().item()),
            "aux_height_loss": None if aux_loss is None else float(aux_loss.detach().item()),
            "z_scale": float(z_scale.detach().item()),
            "weights": {"latent_weight": lw, "latent_recon_weight": lrw, "aux_height_weight": aw},
        },
        "enc_grads": {
            "enc_param_count": len(enc_names),
            "enc_param_names": enc_names,
            "conv_param_names": [enc_names[i] for i in conv_idx],
            "mlp_head_param_names": [enc_names[i] for i in mlp_idx],
            "g_recon": g_recon_report,
            "g_aux": g_aux_report,
            "g_total_enc": _norms_by_group(g_enc_tot, groups),
            "null_checks": {
                "wm_dynamics_loss_on_enc_all_none": bool(dyn_enc_none),
                "latent_loss_on_enc_all_none": bool(lat_enc_none),
                "wm_dynamics_loss_enc_none_count": int(dyn_enc_none_count),
                "latent_loss_enc_none_count": int(lat_enc_none_count),
                "direct_autograd_grad_wm_dynamics_on_enc_all_none": bool(dyn_enc_direct_all_none),
                "direct_autograd_grad_latent_on_enc_all_none": bool(lat_enc_direct_all_none),
                "direct_autograd_grad_wm_dynamics_none_count": int(dyn_enc_direct_none_count),
                "direct_autograd_grad_latent_none_count": int(lat_enc_direct_none_count),
                "enc_param_count": len(enc_slots),
                "note": "z0 and z_tgt are detached (no_grad) in the exact runner forward; encoder gradients of wm_dynamics_loss and latent_loss must be None",
            },
            "R_raw": R_raw,
            "cos_aux_recon": cos_aux_recon,
            "enc_grad_consistency": consistency,
            "groups_definition": {"conv": [enc_names[i] for i in conv_idx], "mlp": [enc_names[i] for i in mlp_idx]},
        },
        "wm_grads": wm_grads,
        "adam_diag": adam_diag,
        "aux_head_present": bool(is_aux),
        "batch_eval_s": 0.0,
    }

    # ---------------- T2 WM k=1..8 validity on the same forward (detached) ----------------
    with torch.no_grad():
        S_hat_det = tuple(t.detach() for t in S_hat)
        S1_det = tuple(t.detach() for t in unflatten_state(s1))
        err_vec = WorldModel.state_error(S_hat_det, S1_det)
        state_m = C.state_error_metrics(err_vec, mask)
        e_bryson = wm_state_error(S_hat_det, S1_det, tuple(float(x) for x in r.wm_nominal))
        e_stats = C.masked_step_stats(e_bryson, mask)
        e_last_stats = C.masked_step_stats(e_bryson[:, -1:], mask[:, -1:])
        contact_m = C.contact_metrics(logits.detach(), contact, mask)
        contact_m["runner_bce_from_err_fn"] = float(bce_runner.detach().item())
        contact_m["runner_bce_abs_diff_vs_metric"] = abs(float(bce_runner.detach().item()) - float(contact_m["runner_bce_exact"]))
        lz_stats = C.masked_step_stats(lz.detach()[:Bz], mask[:Bz])
        latent_k_val = float(((lz.detach()[:, -1] * m_z[:, -1]).sum() / m_z[:, -1].sum().clamp(min=1.0)).item())
        zt = z_tgt.detach().reshape(-1, z_tgt.shape[-1])
        zr = z_recon.detach().reshape(-1, z_recon.shape[-1])
        z_dispersion = {
            "label": "within_model_self_normalized_only",
            "cross_model_latent_distance_computed": False,
            "z_tgt_std_per_horizon_mean": float(z_tgt.detach().std(0).mean().item()),
            "z_tgt_std_over_all_samples": float(zt.std(0).mean().item()),
            "z_recon_std_over_samples": float(zr.std(0).mean().item()),
            "z_tgt_std_min_over_all_samples": float(zt.std(0).min().item()),
            "z_tgt_std_max_over_all_samples": float(zt.std(0).max().item()),
        }
        scan_mae = None
        pred_h_cpu = None
        if pred_h is not None:
            scan_mae = C.scan_mae_strata(pred_h.detach().float(), aux_tgt.float(), scale=C.HEIGHT_TARGET_SCALE_M)
            pred_h_cpu = pred_h.detach().float().cpu().clone()
        z_recon_cpu = z_recon.detach().float().cpu().clone()

    wm_phys = {
        "metric_names": PHYS_METRICS,
        "k1": {m: state_m[m]["k1"] for m in PHYS_METRICS},
        "masked_mean": {m: state_m[m]["masked_mean"] for m in PHYS_METRICS},
        "by_k": {m: state_m[m]["by_k"] for m in PHYS_METRICS},
        "valid_counts_by_step": state_m[PHYS_METRICS[0]]["valid_counts_by_step"],
        "wm_state_error_bryson": e_stats,
        "wm_dynamics_loss": float(loss.detach().item()),
        "e_last_runner_mean": float(e_last.detach().mean().item()),
        "e_last_masked_mean": e_last_stats["k1"],
    }
    t2 = {
        "batch_name": batch["batch_name"],
        "pool_name": batch["pool_name"],
        "kind": batch["kind"],
        "batch_seed": int(batch["batch_seed"]),
        "recon_l1": float(recon.detach().item()),
        "wm_physical_error": wm_phys,
        "contact": contact_m,
        "latent": {
            "z_scale": float(z_scale.detach().item()),
            "lz_by_k": lz_stats["by_k"],
            "lz_k1": lz_stats["k1"],
            "lz_masked_mean": lz_stats["masked_mean"],
            "latent_loss": float(latent_loss.detach().item()),
            "latent_k": latent_k_val,
            "valid_counts_by_step": lz_stats["valid_counts_by_step"],
            "z_dispersion_detail": z_dispersion,
            "label": "within_model_self_normalized_only",
            "cross_model_latent_distance_computed": False,
        },
        "trained_head_scan_mae": scan_mae,
        "mask_checks": {
            "all_ones": bool((mask == 1).all().item()),
            "valid_windows_step1": int((mask[:, 0] > 0).sum().item()),
            "valid_windows_all_steps": int((mask > 0).sum().item()),
            "total_entries": int(mask.numel()),
        },
        "batch_eval_s": time.time() - t_eval,
    }
    lat = {"z_recon": z_recon_cpu, "pred_h_trained": pred_h_cpu}
    t1["batch_eval_s"] = time.time() - t_eval
    return t1, t2, lat


def _make_contract(r: Any, is_aux: bool) -> tuple[dict[str, Any], Any]:
    import torch

    obs = r.obs.detach().clone()
    actor_in = tuple(r.ac.actor[0].weight.shape)
    if actor_in != (512, 469):
        raise RuntimeError(f"actor.0.weight shape {actor_in} != (512, 469)")
    calls = {"n": 0}
    handle = None
    if r.height_head is not None:
        handle = r.height_head.register_forward_hook(lambda _m, _i, _o: calls.__setitem__("n", calls["n"] + 1))
    try:
        r.pol_norm.eval()
        r.ac.eval()
        with torch.no_grad():
            a1 = r.ac.act_inference(r.pol_norm(obs))
            a2 = r.ac.act_inference(r.pol_norm(obs))
        if handle is not None:
            c1 = calls["n"]
            handle.remove()
            handle = None
        else:
            c1 = 0
    finally:
        if handle is not None:
            handle.remove()
    finite = bool(torch.isfinite(a1).all().item() and torch.isfinite(a2).all().item())
    equal_twice = bool(torch.equal(a1, a2))
    c_snapshot = {
        "ok": bool(actor_in == (512, 469) and finite and equal_twice and c1 == 0 and int(a1.shape[-1]) == 23),
        "actor_in_features": int(actor_in[1]),
        "actor_out_features": int(a1.shape[-1]),
        "n_obs": int(obs.shape[0]),
        "obs_dim": int(obs.reshape(obs.shape[0], -1).shape[-1]),
        "actor_first_layer_shape": list(actor_in),
        "height_head_present": bool(r.height_head is not None),
        "height_head_param_count": None if r.height_head is None else int(sum(p.numel() for p in r.height_head.parameters())),
        "height_head_forward_calls": int(c1),
        "actions_finite": finite,
        "bitwise_equal_twice": equal_twice,
        "action_abs_max": float(a1.abs().max().item()),
    }
    if not c_snapshot["ok"]:
        raise RuntimeError(f"inference contract failed: {c_snapshot}")
    return c_snapshot, a1


def _flatten_numeric(obj: Any, prefix: str = "") -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten_numeric(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        if all((isinstance(x, (int, float)) and not isinstance(x, bool)) or x is None for x in obj) and obj:
            for i, x in enumerate(obj):
                out[f"{prefix}[{i}]"] = float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None
    elif isinstance(obj, bool):
        return out
    elif isinstance(obj, (int, float)):
        val = float(obj)
        out[prefix] = val if math.isfinite(val) else None
    return out


def _summarize_flat(objs: list[Any], indices: list[int]) -> dict[str, Any]:
    flats = [_flatten_numeric(objs[i]) for i in indices]
    keys = sorted(set().union(*[set(f.keys()) for f in flats])) if flats else []
    return {"n_batches": len(indices), "metrics": {k: C.quantile_stats([f.get(k) for f in flats]) for k in keys}}


def _summarize_t2(t2_list: list[dict[str, Any]], indices: list[int]) -> dict[str, Any]:
    sel = [t2_list[i] for i in indices]

    def qs(fn):
        return C.quantile_stats([fn(x) for x in sel])

    def by_k_means(getter):
        out = []
        for j in range(C.WM_WINDOW):
            vals = [getter(x)[j] for x in sel]
            vals_n = [float(v) for v in vals if v is not None]
            out.append(sum(vals_n) / len(vals_n) if vals_n else None)
        return out

    def by_k_minmax(getter):
        mins, maxs = [], []
        for j in range(C.WM_WINDOW):
            vals = [float(getter(x)[j]) for x in sel if getter(x)[j] is not None]
            mins.append(min(vals) if vals else None)
            maxs.append(max(vals) if vals else None)
        return mins, maxs

    out: dict[str, Any] = {"n_batches": len(sel), "recon_l1": qs(lambda x: x["recon_l1"])}
    phys: dict[str, Any] = {}
    for m in PHYS_METRICS:
        phys_k1 = qs(lambda x, m=m: x["wm_physical_error"]["k1"][m])
        phys_mask = qs(lambda x, m=m: x["wm_physical_error"]["masked_mean"][m])
        bk = by_k_means(lambda x, m=m: x["wm_physical_error"]["by_k"][m])
        bmin, bmax = by_k_minmax(lambda x, m=m: x["wm_physical_error"]["by_k"][m])
        phys[m] = {"k1": phys_k1, "masked_mean": phys_mask, "by_k_mean": bk, "by_k_min": bmin, "by_k_max": bmax}
    phys["wm_state_error_bryson"] = {
        "k1": qs(lambda x: x["wm_physical_error"]["wm_state_error_bryson"]["k1"]),
        "masked_mean": qs(lambda x: x["wm_physical_error"]["wm_state_error_bryson"]["masked_mean"]),
        "by_k_mean": by_k_means(lambda x: x["wm_physical_error"]["wm_state_error_bryson"]["by_k"]),
    }
    phys["wm_dynamics_loss"] = qs(lambda x: x["wm_physical_error"]["wm_dynamics_loss"])
    phys["e_last_runner_mean"] = qs(lambda x: x["wm_physical_error"]["e_last_runner_mean"])
    phys["e_last_masked_mean"] = qs(lambda x: x["wm_physical_error"]["e_last_masked_mean"])
    out["wm_physical_error"] = phys
    contact: dict[str, Any] = {}
    for key in ("contact_bce", "brier", "acc", "f1"):
        contact[key] = {
            "k1": qs(lambda x, key=key: x["contact"][key]["k1"]),
            "masked_mean": qs(lambda x, key=key: x["contact"][key]["masked_mean"]),
            "by_k_mean": by_k_means(lambda x, key=key: x["contact"][key]["by_k"]),
        }
    contact["f1"]["precision_masked_mean"] = qs(lambda x: x["contact"]["f1"].get("precision_masked_mean"))
    contact["f1"]["recall_masked_mean"] = qs(lambda x: x["contact"]["f1"].get("recall_masked_mean"))
    contact["runner_bce_exact"] = qs(lambda x: x["contact"]["runner_bce_exact"])
    out["contact"] = contact
    out["latent"] = {
        "z_scale": qs(lambda x: x["latent"]["z_scale"]),
        "lz_masked_mean": qs(lambda x: x["latent"]["lz_masked_mean"]),
        "lz_k1": qs(lambda x: x["latent"]["lz_k1"]),
        "lz_by_k_mean": by_k_means(lambda x: x["latent"]["lz_by_k"]),
        "latent_loss": qs(lambda x: x["latent"]["latent_loss"]),
        "latent_k": qs(lambda x: x["latent"]["latent_k"]),
        "z_dispersion_z_tgt_std_per_horizon_mean": qs(lambda x: x["latent"]["z_dispersion_detail"]["z_tgt_std_per_horizon_mean"]),
        "z_tgt_std_over_all_samples": qs(lambda x: x["latent"]["z_dispersion_detail"]["z_tgt_std_over_all_samples"]),
        "z_recon_std_over_samples": qs(lambda x: x["latent"]["z_dispersion_detail"]["z_recon_std_over_samples"]),
        "label": "within_model_self_normalized_only",
        "cross_model_latent_distance_computed": False,
    }
    if all(x["trained_head_scan_mae"] is None for x in sel):
        out["trained_head_scan_mae"] = None
    else:
        scan_fields = ("overall_m", "flat_m", "edge_m", "overall_norm", "flat_norm", "edge_norm")
        out["trained_head_scan_mae"] = {
            f: qs(lambda x, f=f: None if x["trained_head_scan_mae"] is None else x["trained_head_scan_mae"].get(f)) for f in scan_fields
        }
        out["trained_head_scan_mae"]["edge_threshold_m"] = C.EDGE_THRESHOLD_M
    return out


def _find_nonfinite(obj: Any, path: str = "") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_nonfinite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_find_nonfinite(v, f"{path}[{i}]"))
    return bad


def _load_seed_batches(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    seed = int(spec["train_seed"])
    items: list[dict[str, Any]] = []
    input_meta: dict[str, Any] = {}
    pool_specs = C.expected_pool_specs_for_seed(seed)
    for pool_spec in pool_specs:
        pool_name = pool_spec["name"]
        pdir = C.snapshot_pool_dir(pool_name)
        mp = pdir / "meta.json"
        bp = pdir / "batches.pt"
        if not mp.is_file() or not bp.is_file():
            raise FileNotFoundError(f"missing snapshot pool {pool_name}: {mp} / {bp}")
        meta_bytes = mp.read_bytes()
        meta = json.loads(meta_bytes.decode("utf-8"))
        sha_now = C.sha256_file(bp)
        meta_sha_now = C.sha256_file(mp)
        if sha_now != meta.get("batches_pt_sha256"):
            raise RuntimeError(f"snapshot batches.pt sha mismatch in {pool_name}")
        payload = torch.load(bp, map_location="cpu", weights_only=False)
        identity = C.validate_pool_identity(pool_name, meta, payload)
        batches = payload.get("batches", [])
        digests = meta.get("batch_digests", {})
        names_seen: list[str] = []
        for idx, b in enumerate(batches):
            if int(b["batch_seed"]) != int(C.BATCH_SEEDS[idx]):
                raise RuntimeError(f"batch {idx} seed {b['batch_seed']} != ordered {C.BATCH_SEEDS[idx]} in {pool_name}")
            expected_name = f"{pool_name}_b{int(C.BATCH_SEEDS[idx])}"
            if b["batch_name"] != expected_name:
                raise RuntimeError(f"batch {idx} name {b['batch_name']!r} != {expected_name!r}")
            names_seen.append(b["batch_name"])
            dig_now = C.tensor_bundle_digest(C.snapshot_tensors_of(b))
            if digests.get(b["batch_name"]) != dig_now:
                raise RuntimeError(f"batch digest mismatch in {pool_name} / {b['batch_name']}")
            C.validate_snapshot_batch_schema(b)
            C.assert_train8_only(b["window_clip_id"], context=f"diag load {pool_name}/{b['batch_name']} window_clip_id")
            C.assert_train8_only(b["clip_id"], context=f"diag load {pool_name}/{b['batch_name']} clip_id")
            items.append(b)
        if len(names_seen) != len(set(names_seen)):
            raise RuntimeError(f"duplicate batch names in {pool_name}: {names_seen}")
        input_meta[pool_name] = {
            "meta_path": str(mp), "batches_pt": str(bp),
            "batches_pt_sha256": sha_now, "meta_json_sha256": meta_sha_now, "meta_bytes": len(meta_bytes),
            "n_batches": len(batches), "collector_checkpoint": pool_spec["collector"],
            "collection_seed": int(pool_spec["collection_seed"]), "kind": pool_spec["kind"],
            "batch_seeds": list(C.BATCH_SEEDS), "batch_names": names_seen,
            "schema_validated": True, "identity_validation": identity,
            "clip_distribution": meta.get("clip_distribution"),
        }
    if [int(b["batch_seed"]) for b in items] != list(C.BATCH_SEEDS) * 2:
        raise RuntimeError(f"unexpected batch order/seeds: {[int(b['batch_seed']) for b in items]}")
    if len({b["batch_name"] for b in items}) != len(items):
        raise RuntimeError("duplicate batch names across seed pools")
    return items, input_meta

def _child_diag(key: str, args: argparse.Namespace) -> int:
    if args.ledger:
        ok, errs = BL.verify_child_ownership(
            Path(args.ledger), run_id=str(args.run_id), handshake_token=str(args.handshake_token),
            pid=os.getpid(), project_state_path=Path(args.project_state),
        )
        if not ok:
            print(json.dumps({"child": "diag", "checkpoint_key": key, "ownership_ok": False, "errors": errs}, indent=2))
            return 40
    C.prepare_runtime_env()
    import torch

    spec = C.CHECKPOINT_BY_KEY[key]
    is_aux = float(spec["aux_height_weight"]) > 0.0
    t_child = time.time()
    cp = C.resolve_checkpoint_paths(spec, with_sha=True)
    lock_check = C.verify_against_frozen_lock(spec, cp, with_sha=True, require_present=True)
    ck_info = C.inspect_checkpoint_files(cp["model_path"], cp["state_path"], expected_iter=spec["iteration"], expected_seed=spec["train_seed"], expected_aux=spec["aux_height_weight"])
    batches, input_meta = _load_seed_batches(spec)
    cuda_mem_start = C.cuda_mem_info_mib("cuda:0")
    env, vec, r, agent, cfg_info = C.build_matched_env_and_runner(
        seed=int(spec["train_seed"]), aux_weight=float(spec["aux_height_weight"]),
        num_envs=C.NUM_ENVS, device="cuda:0", metadata_cache=(args.metadata_cache != "off"), require_train8=True,
    )
    r.load(cp["model_path"])
    resume_state = C.setup_training_with_resume_lock(r, context=f"{key}: diag")
    load_check = C.verify_loaded_state_against_disk(r, cp["model_path"], cp["state_path"], spec)
    cfg_report = C.assert_matched_runner_cfg(r, float(spec["aux_height_weight"]))
    depth_spec_info = C.depth_spec_report(r.depth_spec)
    if not depth_spec_info["offsets_match_expected"]:
        raise RuntimeError(f"depth frame offsets mismatch: {depth_spec_info}")
    if is_aux and r.height_head is None:
        raise RuntimeError("D' checkpoint has no height_head")
    if not is_aux and r.height_head is not None:
        raise RuntimeError("B-D checkpoint unexpectedly has height_head")
    if int(r.checkpoint_it) != int(spec["iteration"]):
        raise RuntimeError(f"runner checkpoint_it {r.checkpoint_it} != {spec['iteration']}")
    for mod in (r.ac, r.pol_norm, r.wm, r.depth_enc, r.latent_dec, r.height_head):
        if mod is not None:
            mod.eval()
    n_adam = len(r.opt_wm.adam.param_groups[0]["params"]) if hasattr(r.opt_wm, "adam") else None
    n_muon = sum(len(g["params"]) for g in r.opt_wm.muon.param_groups) if getattr(r.opt_wm, "muon", None) is not None else 0
    if n_adam != (32 if is_aux else 28) or n_muon != 2:
        raise RuntimeError(f"opt_wm membership unexpected: adam={n_adam} muon={n_muon}")

    before_state = C.snapshot_tensors(_state_tensors(r))
    before_digest = C.tensor_bundle_digest(before_state)
    guards = _install_guards(r)
    try:
        contract, a_ref = _make_contract(r, is_aux)
        t1_batches, t2_batches, latents, lat_meta = [], [], [], []
        for bi, batch in enumerate(batches):
            t1, t2, lat = _evaluate_batch(r, batch, is_aux=is_aux, spec=spec)
            t1_batches.append(t1)
            t2_batches.append(t2)
            latents.append(lat)
            lat_meta.append({
                "batch_name": batch["batch_name"], "pool_name": batch["pool_name"], "kind": batch["kind"], "batch_seed": int(batch["batch_seed"]),
                "z_recon_sha256": None, "pred_h_trained_sha256": None,
            })
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # contract re-check after evaluation
        calls2 = {"n": 0}
        h2 = r.height_head.register_forward_hook(lambda _m, _i, _o: calls2.__setitem__("n", calls2["n"] + 1)) if r.height_head is not None else None
        try:
            with torch.no_grad():
                a_after = r.ac.act_inference(r.pol_norm(r.obs.detach()))
        finally:
            if h2 is not None:
                h2.remove()
        contract["height_head_forward_calls_after_eval"] = int(calls2["n"])
        contract["bitwise_equal_after_eval"] = bool(torch.equal(a_after, a_ref))
        contract["actions_finite_after_eval"] = bool(torch.isfinite(a_after).all().item())
        contract["ok_after_eval"] = bool(contract["height_head_forward_calls_after_eval"] == 0 and contract["bitwise_equal_after_eval"] and contract["actions_finite_after_eval"])
        if not contract["ok_after_eval"]:
            raise RuntimeError(f"post-eval inference contract failed: {contract}")
    finally:
        _restore_guards(guards)

    after_state = _state_tensors(r)
    inv_state = C.assert_tensors_unchanged(before_state, after_state, context=f"{key}: frozen diagnostic eval")
    cp_after = C.resolve_checkpoint_paths(spec, with_sha=True)
    disk_unchanged = cp_after["model_sha256"] == cp["model_sha256"] and cp_after["state_sha256"] == cp["state_sha256"]
    if not disk_unchanged:
        raise RuntimeError("frozen checkpoint disk SHA-256 changed during diagnostics")

    t1_summary = {
        "pooled": _summarize_flat(t1_batches, list(range(8))),
        "from_B": _summarize_flat(t1_batches, [0, 1, 2, 3]),
        "from_Dp": _summarize_flat(t1_batches, [4, 5, 6, 7]),
    }
    t2_summary = {
        "pooled": _summarize_t2(t2_batches, list(range(8))),
        "from_B": _summarize_t2(t2_batches, [0, 1, 2, 3]),
        "from_Dp": _summarize_t2(t2_batches, [4, 5, 6, 7]),
    }
    # latent export for pure-CPU offline Ridge probing
    lat_batches = []
    for i, (batch, lat) in enumerate(zip(batches, latents)):
        lat_batches.append({
            "batch_name": batch["batch_name"], "pool_name": batch["pool_name"], "kind": batch["kind"], "batch_seed": int(batch["batch_seed"]),
            "z_recon": lat["z_recon"], "pred_h_trained": lat["pred_h_trained"],
            "aux_height_tgt": batch["aux_height_tgt"].clone(),
            "clip_id": batch["clip_id"], "terrain_id": batch["terrain_id"], "env_id": batch["env_id"], "ep_step": batch["ep_step"],
            "episode_uid": batch["episode_uid"], "depth_delay": batch["depth_delay"], "done_at_s1": batch["done_at_s1"],
            "sample_window_idx": batch["sample_window_idx"], "sample_step": batch["sample_step"],
        })
        lat_meta[i]["z_recon_shape"] = list(lat["z_recon"].shape)
        lat_meta[i]["z_recon_sha256"] = C.tensor_bundle_digest({"z_recon": lat["z_recon"]})
        lat_meta[i]["pred_h_trained_shape"] = None if lat["pred_h_trained"] is None else list(lat["pred_h_trained"].shape)
        lat_meta[i]["pred_h_trained_sha256"] = None if lat["pred_h_trained"] is None else C.tensor_bundle_digest({"pred_h_trained": lat["pred_h_trained"]})
    lat_dir = C.latent_dir_for(spec)
    lat_dir.mkdir(parents=True, exist_ok=True)
    lat_path = lat_dir / "latents.pt"
    lat_payload = {
        "schema_version": "phase3c_frozen_latents_v1",
        "checkpoint_key": key, "arm": spec["arm"], "arm_slug": spec["arm_slug"], "iteration": int(spec["iteration"]), "train_seed": int(spec["train_seed"]),
        "aux_height_weight": float(spec["aux_height_weight"]), "batches": lat_batches,
        "note": "Rows align with the snapshot batches' recon_in rows (Br=512; sample_window_idx=row//8, sample_step=row%8). Frozen encoder z_recon; pred_h_trained only for D'.",
    }
    C.atomic_torch_save(lat_path, lat_payload)
    lat_meta_payload = {
        "schema_version": "phase3c_frozen_latents_meta_v1", "checkpoint_key": key, "latents_pt": str(lat_path),
        "latents_pt_sha256": C.sha256_file(lat_path), "batches": lat_meta,
        "generated_at": BL.epoch_to_iso(time.time()),
    }
    C.atomic_write_json(lat_dir / "meta.json", lat_meta_payload)

    nonfinite = _find_nonfinite({"t1": t1_batches, "t2": t2_batches, "t1_summary": t1_summary, "t2_summary": t2_summary, "contract": contract})
    if nonfinite:
        raise FloatingPointError(f"non-finite values in diagnostics: {nonfinite[:10]}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_alloc = float(torch.cuda.max_memory_allocated() / (1024.0**2))
        peak_res = float(torch.cuda.max_memory_reserved() / (1024.0**2))
    else:
        peak_alloc = peak_res = None
    cuda_mem_end = C.cuda_mem_info_mib("cuda:0")
    result = {
        "schema_version": RESULT_SCHEMA,
        "generated_at": BL.epoch_to_iso(time.time()),
        "checkpoint_key": key,
        "checkpoint": spec,
        "paths": {
            "model_path": cp["model_path"], "state_path": cp["state_path"],
            "model_sha256": cp["model_sha256"], "state_sha256": cp["state_sha256"],
            "model_sha256_after": cp_after["model_sha256"], "state_sha256_after": cp_after["state_sha256"],
            "model_bytes": cp["model_bytes"], "state_bytes": cp["state_bytes"],
            "latents_pt": str(lat_path), "latents_pt_sha256": lat_meta_payload["latents_pt_sha256"],
        },
        "input_snapshots": input_meta,
        "checkpoint_contract": ck_info,
        "frozen_lock_cross_check": lock_check,
        "config_check": cfg_report,
        "config": {
            "env": cfg_info["env_cfg"], "agent": cfg_info["agent_cfg"], "weights_info": cfg_info["weights_info"],
            "depth_spec": depth_spec_info,
            "legacy_use_metadata_cache_flag": False, "metadata_cache_mode": str(args.metadata_cache),
            "metadata_cache_enabled": bool(args.metadata_cache != "off"),
            "metadata_cache_lossless_verified": bool(dict(cfg_info.get("metadata_cache", {})).get("lossless_verified", False)),
            "metadata_cache_verified_by_build": bool(cfg_info.get("metadata_cache_verified", False)),
            "metadata_cache": dict(cfg_info.get("metadata_cache", {})),
        },
        "depth_spec": depth_spec_info,
        "resume_lock": resume_state,
        "load_verification": load_check,
        "schema_validation": {"all_ok": True, "source": "snapshot batches validated in _load_seed_batches (validate_snapshot_batch_schema per batch + pool identity)"},
        "contract": contract,
        "invariants": {
            "tensor_state": inv_state,
            "xi_tensors_included_in_state_digest": bool(any(k.startswith("mdp.xi_") for k in before_state)),
            "state_digest_before": before_digest,
            "disk_unchanged": bool(disk_unchanged),
        },
        "t1": {"batches": t1_batches, "summary": t1_summary},
        "t2": {"batches": t2_batches, "summary": t2_summary},
        "latents_export": lat_meta_payload,
        "finite_all": True,
        "timings": {"child_total_s": time.time() - t_child},
        "peak_vram": {
            "cuda_mem_info_start": cuda_mem_start,
            "cuda_mem_info_end": cuda_mem_end,
            "torch_peak_allocated_mib": peak_alloc,
            "torch_peak_reserved_mib": peak_res,
        },
        "cuda_mem_info_start": cuda_mem_start,
        "cuda_mem_info_end": cuda_mem_end,
        "torch_peak_allocated_mib": peak_alloc,
        "torch_peak_reserved_mib": peak_res,
        "pid": os.getpid(),
    }
    out_dir = C.EXPERIMENTS_P3C / "diag" / C.safe_checkpoint_dirname(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "result.json"
    C.atomic_write_json(out_path, result)
    print(json.dumps({"child": "diag", "checkpoint_key": key, "ok": True, "result": str(out_path), "latents_pt": str(lat_path), "invariance_max_abs_diff": inv_state["max_abs_diff"]}, indent=2), flush=True)
    return 0


def _dry_run_plan(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    ok = True
    ckpts = []
    for spec in C.CHECKPOINT_SPECS:
        entry: dict[str, Any] = {
            "checkpoint_key": spec["key"], "arm": spec["arm"], "train_seed": spec["train_seed"], "iteration": spec["iteration"],
            "aux_height_weight": spec["aux_height_weight"],
            "batches": {"pools": [f"pool_s{spec['train_seed']}_from_B", f"pool_s{spec['train_seed']}_from_Dp"], "batch_seeds": list(C.BATCH_SEEDS), "n_batches": 8},
            "outputs": {"result_json": str(C.EXPERIMENTS_P3C / "diag" / C.safe_checkpoint_dirname(spec) / "result.json"), "latents_pt": str(C.latent_dir_for(spec) / "latents.pt"), "latents_meta": str(C.latent_dir_for(spec) / "meta.json")},
        }
        try:
            cp = C.resolve_checkpoint_paths(spec, with_sha=False)
            entry["checkpoint_files"] = cp
            entry["frozen_lock_cross_check"] = C.verify_against_frozen_lock(spec, cp, with_sha=False)
        except Exception as exc:  # noqa: BLE001
            entry["checkpoint_error"] = str(exc)
            ok = False
        snap_ready = all((C.snapshot_pool_dir(p) / "batches.pt").is_file() and (C.snapshot_pool_dir(p) / "meta.json").is_file() for p in (f"pool_s{spec['train_seed']}_from_B", f"pool_s{spec['train_seed']}_from_Dp"))
        entry["snapshot_inputs_ready"] = bool(snap_ready)
        ckpts.append(entry)
    plan = {
        "schema_version": "phase3c_diag_plan_v1", "execute": False, "dry_run": True,
        "metadata_cache_mode": str(args.metadata_cache),
        "matched_config": {
            "task": C.TASK, "num_envs": C.NUM_ENVS, "eval_batches_per_checkpoint": 8,
            "batch_seeds": list(C.BATCH_SEEDS), "wm_window": C.WM_WINDOW, "wm_batch": C.WM_BATCH,
            "latent_windows": C.LATENT_WINDOWS, "latent_recon_images": C.LATENT_RECON_IMAGES, "depth_recon_clean": True,
            "exact_scan": True, "wm_amp": "bf16",
            "depth_history_frames": 8, "depth_history_skip": C.EXPECTED_DEPTH_SKIP,
            "depth_frame_offsets": list(C.EXPECTED_DEPTH_FRAME_OFFSETS), "depth_delay_range": [0, 1], "cuda_graph_wm": False, "cuda_graph_policy": False, "compile": False, "compile_policy": False,
            "legacy_use_metadata_cache_flag": False, "metadata_cache_mode": str(args.metadata_cache),
            "allowed_motion_ids": list(C.TRAIN8), "forbidden_heldout_motion_ids": list(C.UNSEEN4),
            "zero_optimizer_step": True, "zero_normalizer_update": True, "invent_aux_head_on_BD": False,
        },
        "checkpoints": ckpts,
        "outputs": {"t1_grad_diagnostics": str(C.ARTIFACTS_P3C / "T1_grads/t1_grad_diagnostics.json"), "t2_wm_validity": str(C.ARTIFACTS_P3C / "T2_probe_wm/t2_wm_validity.json")},
        "ledger": str(Path(args.ledger)),
        "project_state": str(Path(args.project_state)),
        "requires": "--execute",
        "note": "Dry-run only: no GPU touch, no directory or ledger writes.",
    }
    return (0 if ok else 3), plan


def _validate_child_result(res: dict[str, Any], spec: dict[str, Any], preflight: dict[str, Any] | None = None) -> list[str]:
    errs: list[str] = []
    if not isinstance(res, dict) or res.get("schema_version") != RESULT_SCHEMA:
        return ["bad or missing result schema"]
    if res.get("checkpoint_key") != spec["key"]:
        errs.append(f"checkpoint_key {res.get('checkpoint_key')!r} != {spec['key']!r}")
    inv = res.get("invariants", {})
    if not inv.get("tensor_state", {}).get("ok"):
        errs.append("tensor state invariance failed")
    elif float(inv["tensor_state"].get("max_abs_diff", 1.0)) != 0.0:
        errs.append("tensor state max_abs_diff != 0.0")
    if not inv.get("disk_unchanged"):
        errs.append("disk SHA unchanged flag false")
    if inv.get("xi_tensors_included_in_state_digest") is not True:
        errs.append("xi tensors not included in state digest")
    if res.get("depth_spec", {}).get("offsets_match_expected") is not True or int(res.get("depth_spec", {}).get("skip", -1)) != C.EXPECTED_DEPTH_SKIP:
        errs.append("depth_spec skip/offsets mismatch")
    if res.get("resume_lock", {}).get("resume_publish_intercepted") != 1 or res.get("resume_lock", {}).get("hook_ran_before_runner_line_491") is not True:
        errs.append("sidecar resume lock hook missing")
    lv = res.get("load_verification", {})
    if lv.get("ok") is not True or lv.get("summary", {}).get("all_exact_equal") is not True or float(lv.get("summary", {}).get("max_abs_diff", 1.0)) != 0.0:
        errs.append("exact load verification failed")
    if res.get("schema_validation", {}).get("all_ok") is not True:
        errs.append("schema validation failed")
    cl = res.get("config", {})
    if cl.get("metadata_cache_enabled") and (cl.get("metadata_cache_lossless_verified") is not True or cl.get("metadata_cache_verified_by_build") is not True):
        errs.append("metadata cache enabled but lossless verification not established")
    if preflight is not None:
        exp_pools = [p["name"] for p in C.expected_pool_specs_for_seed(spec["train_seed"])]
        inp = res.get("input_snapshots", {})
        if not isinstance(inp, dict) or set(inp.keys()) != set(exp_pools):
            errs.append(f"child input_snapshots pools {None if not isinstance(inp, dict) else sorted(inp.keys())} != {exp_pools}")
        else:
            for pn in exp_pools:
                pf = preflight.get(pn, {})
                got = inp[pn]
                if got.get("batches_pt_sha256") != pf.get("batches_pt_sha256"):
                    errs.append(f"child {pn} batches_pt sha != preflight")
                if got.get("meta_json_sha256") != pf.get("meta_json_sha256"):
                    errs.append(f"child {pn} meta_json sha != preflight")
                if str(got.get("batches_pt")) != str(pf.get("batches_pt")) or str(got.get("meta_path")) != str(pf.get("meta_path")):
                    errs.append(f"child {pn} snapshot paths != preflight")
                if got.get("collector_checkpoint") != pf.get("collector_checkpoint") or int(got.get("collection_seed", -1)) != int(pf.get("collection_seed", -2)):
                    errs.append(f"child {pn} collector/seed != preflight")
                if list(got.get("batch_seeds", [])) != list(C.BATCH_SEEDS):
                    errs.append(f"child {pn} batch_seeds != ordered {list(C.BATCH_SEEDS)}")
    c = res.get("contract", {})
    if not (c.get("ok") and c.get("ok_after_eval")):
        errs.append("inference contract failed")
    if int(c.get("height_head_forward_calls", -1)) != 0 or int(c.get("height_head_forward_calls_after_eval", -1)) != 0:
        errs.append("height_head forward calls != 0")
    if spec["aux_height_weight"] == 0.0 and c.get("height_head_present") is not False:
        errs.append("B-D contract reports height_head present")
    if res.get("finite_all") is not True:
        errs.append("finite_all is not true")
    t1 = res.get("t1", {})
    t2 = res.get("t2", {})
    if len(t1.get("batches", [])) != 8 or len(t2.get("batches", [])) != 8:
        errs.append("expected 8 T1/T2 batches")
    names1 = [b.get("batch_name") for b in t1.get("batches", [])]
    names2 = [b.get("batch_name") for b in t2.get("batches", [])]
    if names1 != names2:
        errs.append("T1/T2 batch order mismatch")
    expected_names = [f"{p}_b{sd}" for p in (f"pool_s{spec['train_seed']}_from_B", f"pool_s{spec['train_seed']}_from_Dp") for sd in C.BATCH_SEEDS]
    if names1 != expected_names:
        errs.append(f"batch names/order mismatch: {names1} != {expected_names}")
    lat = res.get("latents_export", {})
    lp = Path(str(lat.get("latents_pt", "")))
    if not lp.is_file():
        errs.append("latents.pt missing")
    elif C.sha256_file(lp) != lat.get("latents_pt_sha256"):
        errs.append("latents.pt sha mismatch")
    if _find_nonfinite({"t1": t1, "t2": t2, "contract": c}):
        errs.append("non-finite values in child result")
    return errs


def _execute_impl(args: argparse.Namespace) -> int:
    lock_info = C.require_frozen_lock_ok()
    led_path = Path(args.ledger)
    ps_path = Path(args.project_state)
    # Pre-flight snapshot availability + hashes for both seed groups
    seed_meta: dict[str, Any] = {}
    for seed in (42, 43):
        for pool_spec in C.expected_pool_specs_for_seed(seed):
            pool_name = pool_spec["name"]
            pdir = C.snapshot_pool_dir(pool_name)
            mp, bp = pdir / "meta.json", pdir / "batches.pt"
            if not mp.is_file() or not bp.is_file():
                raise SystemExit(f"missing snapshot pool {pool_name}; run run_p3c_collect_snapshots.py --execute first")
            m = json.loads(mp.read_text(encoding="utf-8"))
            try:
                C.validate_pool_identity(pool_name, m)
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"preflight pool identity failed for {pool_name}: {type(exc).__name__}: {exc}")
            sha_now = C.sha256_file(bp)
            meta_sha_now = C.sha256_file(mp)
            if m.get("batches_pt_sha256") != sha_now:
                raise SystemExit(f"snapshot sha mismatch for {pool_name}")
            seed_meta[pool_name] = {
                "batches_pt": str(bp), "meta_path": str(mp),
                "batches_pt_sha256": sha_now, "meta_json_sha256": meta_sha_now,
                "collector_checkpoint": pool_spec["collector"], "collection_seed": int(pool_spec["collection_seed"]),
                "kind": pool_spec["kind"], "batch_seeds": list(C.BATCH_SEEDS),
            }
    BL.init_ledger(led_path, project_state_path=ps_path)
    results = []
    for spec in C.CHECKPOINT_SPECS:
        key = spec["key"]
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
        run_id = f"p3c_diag_{spec['arm_slug']}_{spec['iteration']}_{stamp}"
        token = secrets.token_hex(16)
        out_dir = C.EXPERIMENTS_P3C / "diag" / C.safe_checkpoint_dirname(spec)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "child.log"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--checkpoint-key", key, "--ledger", str(led_path), "--project-state", str(ps_path), "--run-id", run_id, "--handshake-token", token, "--metadata-cache", str(args.metadata_cache)]
        BL.reserve_run(led_path, run_id=run_id, kind="frozen_diag", tag=key, cmd=" ".join(shlex.quote(c) for c in cmd), handshake_token=token, project_state_path=ps_path, require_running=True, supervisor_pid=os.getpid())
        try:
            res = C.run_child_subprocess(cmd, log_path, float(args.wall_cap_s))
        except Exception as exc:  # noqa: BLE001
            now_t = float(time.time())
            res = {"pid": int(os.getpid()), "exit_code": -1, "timed_out": False, "start_epoch": now_t, "end_epoch": now_t, "elapsed_s": 0.0, "nvidia_smi_status": "unavailable", "peak_smi_mib": None, "sampler_error": f"launch_error: {type(exc).__name__}: {exc}", "sampler_summary": None, "log": str(log_path)}
        val_errs: list[str] = []
        child_res = None
        result_path = out_dir / "result.json"
        if res["exit_code"] == 0 and not res["timed_out"]:
            try:
                child_res = json.loads(result_path.read_text(encoding="utf-8"))
                val_errs = _validate_child_result(child_res, spec, seed_meta)
            except Exception as exc:  # noqa: BLE001
                val_errs = [f"result validation error: {type(exc).__name__}: {exc}"]
        status = "completed" if (res["exit_code"] == 0 and not res["timed_out"] and not val_errs) else ("timeout" if res["timed_out"] else "failed")
        sampler_summary = res.get("sampler_summary") or {
            "nvidia_smi_status": res.get("nvidia_smi_status", "unavailable"),
            "sampler_error": res.get("sampler_error"),
            "peak_smi_mib": res.get("peak_smi_mib"),
        }
        peak_fields = C.build_peak_vram_record(sampler_summary, None if child_res is None else child_res.get("peak_vram"))
        run_rec = {
            "run_id": run_id, "kind": "frozen_diag", "tag": key, "checkpoint_key": key, "pid": int(res["pid"]),
            "cmd": " ".join(shlex.quote(c) for c in cmd), "status": status, "exit_code": int(res["exit_code"]), "timed_out": bool(res["timed_out"]),
            "start_epoch": res["start_epoch"], "end_epoch": res["end_epoch"],
            "log": str(log_path), "validation_errors": val_errs, "result_json": str(result_path),
            "latents_pt_sha256": None if child_res is None else child_res.get("latents_export", {}).get("latents_pt_sha256"),
            **peak_fields,
        }
        BL.finalize_run(led_path, run_rec, project_state_path=ps_path)
        results.append((spec, run_rec, child_res))
        print(f"[p3c_diag] ckpt={key} status={status} exit={res['exit_code']} wall_s={res['elapsed_s']:.1f} peak_vram_mib={peak_fields['peak_vram_mib']} source={peak_fields['peak_vram_source']} smi={peak_fields['nvidia_smi_status']}", flush=True)
        if status != "completed":
            print(json.dumps({"error": "frozen diag run failed", "run": run_rec}, indent=2), flush=True)
            return 1
    # ---- rehash all snapshot pool files on disk before accepting / merging (P1.6) ----
    rehash_errors: list[str] = []
    for pool_name, pf in seed_meta.items():
        try:
            bp_sha = C.sha256_file(Path(pf["batches_pt"]))
            mp_sha = C.sha256_file(Path(pf["meta_path"]))
        except Exception as exc:  # noqa: BLE001
            rehash_errors.append(f"{pool_name}: hash error {type(exc).__name__}: {exc}")
            continue
        if bp_sha != pf["batches_pt_sha256"]:
            rehash_errors.append(f"{pool_name}: batches.pt changed after preflight ({bp_sha} != {pf['batches_pt_sha256']})")
        if mp_sha != pf["meta_json_sha256"]:
            rehash_errors.append(f"{pool_name}: meta.json changed after preflight ({mp_sha} != {pf['meta_json_sha256']})")
    if rehash_errors:
        print(json.dumps({"error": "snapshot files changed during diagnostics; refusing to merge", "rehash_errors": rehash_errors}, indent=2), flush=True)
        return 1
    # ---- merge into canonical T1 / T2 JSONs ----
    ledger_snap = BL.budget_snapshot(BL.load_ledger(led_path, project_state_path=ps_path))
    t1_ckpts: dict[str, Any] = {}
    t2_ckpts: dict[str, Any] = {}
    overview_t1: dict[str, Any] = {}
    overview_t2: dict[str, Any] = {}
    for spec, rec, child_res in results:
        key = spec["key"]
        t1_ckpts[key] = {
            "checkpoint": spec,
            "paths": child_res["paths"],
            "outputs": {"result_json": rec["result_json"]},
            "checkpoint_contract": child_res["checkpoint_contract"],
            "config_check": child_res["config_check"],
            "config": child_res["config"],
            "depth_spec": child_res.get("depth_spec"),
            "resume_lock": child_res.get("resume_lock"),
            "load_verification": child_res.get("load_verification"),
            "input_snapshots": child_res.get("input_snapshots"),
            "contract": child_res["contract"],
            "invariants": child_res["invariants"],
            "batches": child_res["t1"]["batches"],
            "summary": child_res["t1"]["summary"],
        }
        t2_ckpts[key] = {
            "checkpoint": spec,
            "paths": child_res["paths"],
            "outputs": {"result_json": rec["result_json"]},
            "depth_spec": child_res.get("depth_spec"),
            "resume_lock": child_res.get("resume_lock"),
            "load_verification": child_res.get("load_verification"),
            "contract": child_res["contract"],
            "invariants": child_res["invariants"],
            "input_snapshots": child_res["input_snapshots"],
            "batches": child_res["t2"]["batches"],
            "summary": child_res["t2"]["summary"],
            "latents_export": child_res["latents_export"],
        }
        pm = child_res["t1"]["summary"]["pooled"]["metrics"]

        def g(path: str, stat: str = "p50"):
            d = pm.get(path)
            return None if not isinstance(d, dict) else d.get(stat)

        overview_t1[key] = {
            "aux_head_present": bool(spec["aux_height_weight"] > 0.0), "train_seed": spec["train_seed"], "iteration": spec["iteration"],
            "pooled_R_raw_total_median": g("enc_grads.R_raw.total"), "pooled_R_raw_conv_median": g("enc_grads.R_raw.conv"), "pooled_R_raw_mlp_median": g("enc_grads.R_raw.mlp"),
            "pooled_R_adam_precond_total_median": g("adam_diag.R_adam_precond.total"),
            "pooled_cos_aux_recon_total_median": g("enc_grads.cos_aux_recon.total"),
            "pooled_clip_scale_median": g("wm_grads.clip.clip_scale"),
            "pooled_pre_clip_total_norm_median": g("wm_grads.clip.pre_clip_global_norm_total"),
            "pooled_u_recon_total_median": g("adam_diag.u_recon.total_l2"),
            "pooled_u_aux_total_median": g("adam_diag.u_aux.total_l2"),
            "pooled_delta_recon_total_median": g("adam_diag.delta_theta_recon_only.total_l2"),
            "pooled_delta_aux_total_median": g("adam_diag.delta_theta_aux_only.total_l2"),
            "pooled_cos_delta_combined_recon_total_median": g("adam_diag.cos_delta_combined_recon.total"),
        }
        pm2 = child_res["t2"]["summary"]["pooled"]

        def g2(path: str, stat: str = "mean"):
            cur: Any = pm2
            for part in path.split("."):
                if not isinstance(cur, dict) or part not in cur:
                    return None
                cur = cur[part]
            return cur.get(stat) if isinstance(cur, dict) else cur

        overview_t2[key] = {
            "aux_head_present": bool(spec["aux_height_weight"] > 0.0), "train_seed": spec["train_seed"], "iteration": spec["iteration"],
            "pooled_recon_l1_mean": g2("recon_l1"),
            "pooled_wm_dynamics_loss_mean": g2("wm_physical_error.wm_dynamics_loss"),
            "pooled_k1_pelvis_pos_l2_mean": g2("wm_physical_error.pelvis_pos_l2_m.k1"),
            "pooled_masked_pelvis_pos_l2_mean": g2("wm_physical_error.pelvis_pos_l2_m.masked_mean"),
            "pooled_masked_joint_q_mae_mean": g2("wm_physical_error.joint_q_mae_rad.masked_mean"),
            "pooled_k1_contact_bce_mean": g2("contact.contact_bce.k1"),
            "pooled_masked_contact_bce_mean": g2("contact.contact_bce.masked_mean"),
            "pooled_masked_contact_f1_mean": g2("contact.f1.masked_mean"),
            "pooled_latent_loss_mean": g2("latent.latent_loss"),
            "pooled_trained_head_overall_mae_mean": g2("trained_head_scan_mae.overall_m"),
            "pooled_trained_head_edge_mae_mean": g2("trained_head_scan_mae.edge_m"),
        }
    t1_doc = {
        "schema_version": "phase3c_t1_grad_diagnostics_v1",
        "generated_at": BL.epoch_to_iso(time.time()),
        "phase": "phase3c",
        "note": (
            "Frozen late-stage T1 gradient diagnostics on identical saved Train-8-only snapshot batches. "
            "No opt_wm/opt_pi/opt_v step, no normalizer update, no wm.update_z_stats call; B-D never receives a dummy auxiliary head. "
            "Adam-preconditioned diagnostics are read-only float64 evaluations from the saved opt_wm.adam exp_avg/exp_avg_sq/step."
        ),
        "checkpoints": t1_ckpts,
        "cross_checkpoint_overview": overview_t1,
        "snapshot_inputs": seed_meta,
        "ledger_snapshot": ledger_snap,
    }
    t2_doc = {
        "schema_version": "phase3c_t2_wm_validity_v1",
        "generated_at": BL.epoch_to_iso(time.time()),
        "phase": "phase3c",
        "note": (
            "Frozen world-model k=1..8 validity on the same paired snapshot windows and masks. "
            "Latent projection error lz(k) is strictly within-model self-normalized and NOT a cross-model latent coordinate distance."
        ),
        "checkpoints": t2_ckpts,
        "cross_checkpoint_overview": overview_t2,
        "snapshot_inputs": seed_meta,
        "latent_export_root": str(C.EXPERIMENTS_P3C / "latents"),
        "ledger_snapshot": ledger_snap,
    }
    C.atomic_write_json(C.ARTIFACTS_P3C / "T1_grads/t1_grad_diagnostics.json", t1_doc)
    C.atomic_write_json(C.ARTIFACTS_P3C / "T2_probe_wm/t2_wm_validity.json", t2_doc)
    manifest = {
        "schema_version": "phase3c_diag_manifest_v1", "generated_at": BL.epoch_to_iso(time.time()),
        "t1_json": {"path": str(C.ARTIFACTS_P3C / "T1_grads/t1_grad_diagnostics.json"), "sha256": C.sha256_file(C.ARTIFACTS_P3C / "T1_grads/t1_grad_diagnostics.json")},
        "t2_json": {"path": str(C.ARTIFACTS_P3C / "T2_probe_wm/t2_wm_validity.json"), "sha256": C.sha256_file(C.ARTIFACTS_P3C / "T2_probe_wm/t2_wm_validity.json")},
        "runs": [r for _, r, _ in results],
        "ledger_snapshot": ledger_snap,
    }
    C.atomic_write_json(C.EXPERIMENTS_P3C / "diag/diag_manifest.json", manifest)
    print(json.dumps({"summary": "frozen diag complete", "checkpoints": list(t1_ckpts.keys()), "t1_json": manifest["t1_json"], "t2_json": manifest["t2_json"]}, indent=2), flush=True)
    return 0


def _execute(args: argparse.Namespace) -> int:
    with BL.gpu_single_lock():
        return _execute_impl(args)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="Run the 8 frozen checkpoint diagnostics on GPU (authorized only after T0-D audit)")
    ap.add_argument("--metadata-cache", choices=("verified-lossless", "off"), default="verified-lossless", help="Lossless verified metadata.yaml cache mode")
    ap.add_argument("--ledger", default=str(BL.DEFAULT_LEDGER))
    ap.add_argument("--project-state", default=str(BL.DEFAULT_PROJECT_STATE))
    ap.add_argument("--wall-cap-s", type=float, default=3600.0)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--checkpoint-key", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--handshake-token", default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.child:
        if not args.checkpoint_key or args.checkpoint_key not in C.CHECKPOINT_BY_KEY:
            raise SystemExit(f"--child requires a valid --checkpoint-key, got {args.checkpoint_key!r}")
        return _child_diag(args.checkpoint_key, args)
    if not args.execute:
        code, plan = _dry_run_plan(args)
        print(json.dumps(plan, indent=2))
        return code
    return _execute(args)


if __name__ == "__main__":
    sys.exit(main())
