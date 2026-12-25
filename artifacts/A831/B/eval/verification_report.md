# A831 串行原生 robust 评估：B 独立核验报告

- 时间：2026-12-25T15:04:19+0800（CPU-only 后验核验，未占 GPU）
- 总判定：**PASS**；errors=0
- 评估序列：status=completed，5 节点成功（含可选 H0_3000/H0_30000），skipped=[]，failures=0
- 预算：额外墙钟 1154.99 s / 硬限 2021 s；节点 supervisor 墙钟合计 1112.00 s；先前已用 7338.597 s，累计 8493.583 s / 9360 s，剩余 866.417 s

## 节点原生评分（eval_tracker robust，8 回合，unfinished=0）

| 节点 | wall_s | episodes | survive | success | strict | label_agree | max_xy_median | onset med/p90 | T×N | steps |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| A831_1000 | 225.1 | 8 | 0.0 | 0.0 | 0.0 | 0.951277494430542 | 0.17283707857131958 | 0.068562351167202/0.3220154047012329 | 49×8 | 49 |
| A831_2000 | 218.1 | 8 | 0.0 | 0.0 | 0.0 | 0.961527407169342 | 0.10003997385501862 | 0.058430153876543045/0.31817394495010376 | 49×8 | 49 |
| A831_3000 | 232.1 | 8 | 0.375 | 0.375 | 0.25 | 0.9711975455284119 | 0.3316415846347809 | 0.12234283983707428/0.29907870292663574 | 217×8 | 217 |
| H0_3000 | 219.6 | 8 | 0.0 | 0.0 | 0.0 | 0.9163058996200562 | 0.12481172382831573 | 0.13558372855186462/0.20958951115608215 | 49×8 | 49 |
| H0_30000 | 217.1 | 8 | 0.0 | 0.0 | 0.0 | 0.9055117964744568 | 0.13652192056179047 | 0.13406112790107727/0.2677967846393585 | 49×8 | 49 |

## 每节点核验要点

### A831_1000
- errors=[]；E output_validation={'ok': True, 'errors': [], 'n_errors': 0}；checkpoint 双哈希匹配=True/True
- 初态：相位=[0.0] 帧本地=[0] sidecar=[0] 全局帧=[391467] clip=[831]；关节扰动 max/σ=0.0997/0.0505 rad；根部 xy/z max=0.0490/0.0059 m；重置统计 [32.0, 11.0, 3.0, 0.0]
- 扰动：odo_drift σ=0.0241 xy_max=0.0492 delay=[0.05723791942000389, 0.0994015783071518]；xi_dyn σ=0.5231；actuator_lag=[0.0, 4.0]；obs noise 最大值均≤规定界：True；动作噪声 σ/关系 diff=1.0009/0.0
- 轨迹：active0全真=True，各环境步数=[49, 47, 47, 46, 41, 47, 49, 48]，首次完成=8/8，未完成=0，bad=0，f0/f1/帧范围=[391467, 391515]/[391468, 391516]/[1, 49] 且 frame_local1=f1-391467；接触力 shape=[49, 8, 9, 4, 3] max|Fz|=616.9；solver nefc=[23, 119] niter=[1, 9] overflow_max=1536
- 缓存：{'total_metadata_loads': 815, 'hits': 814, 'misses': 1, 'lossless_verified': True, 'raw_sha256': '8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d', 'canonical_equal': True}；patch_proof={'upstream_sha256': '9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e', 'strip_equals_original': True}

### A831_2000
- errors=[]；E output_validation={'ok': True, 'errors': [], 'n_errors': 0}；checkpoint 双哈希匹配=True/True
- 初态：相位=[0.0] 帧本地=[0] sidecar=[0] 全局帧=[391467] clip=[831]；关节扰动 max/σ=0.0997/0.0505 rad；根部 xy/z max=0.0490/0.0059 m；重置统计 [32.0, 11.0, 3.0, 0.0]
- 扰动：odo_drift σ=0.0241 xy_max=0.0492 delay=[0.05723791942000389, 0.0994015783071518]；xi_dyn σ=0.5252；actuator_lag=[0.0, 4.0]；obs noise 最大值均≤规定界：True；动作噪声 σ/关系 diff=1.0121/0.0
- 轨迹：active0全真=True，各环境步数=[49, 47, 48, 49, 47, 49, 49, 49]，首次完成=8/8，未完成=0，bad=0，f0/f1/帧范围=[391467, 391515]/[391468, 391516]/[1, 49] 且 frame_local1=f1-391467；接触力 shape=[49, 8, 9, 4, 3] max|Fz|=684.1；solver nefc=[23, 119] niter=[1, 10] overflow_max=1536
- 缓存：{'total_metadata_loads': 815, 'hits': 814, 'misses': 1, 'lossless_verified': True, 'raw_sha256': '8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d', 'canonical_equal': True}；patch_proof={'upstream_sha256': '9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e', 'strip_equals_original': True}

### A831_3000
- errors=[]；E output_validation={'ok': True, 'errors': [], 'n_errors': 0}；checkpoint 双哈希匹配=True/True
- 初态：相位=[0.0] 帧本地=[0] sidecar=[0] 全局帧=[391467] clip=[831]；关节扰动 max/σ=0.0997/0.0505 rad；根部 xy/z max=0.0490/0.0059 m；重置统计 [32.0, 11.0, 3.0, 0.0]
- 扰动：odo_drift σ=0.0241 xy_max=0.0492 delay=[0.05723791942000389, 0.0994015783071518]；xi_dyn σ=0.6033；actuator_lag=[0.0, 4.0]；obs noise 最大值均≤规定界：True；动作噪声 σ/关系 diff=1.0082/0.0
- 轨迹：active0全真=True，各环境步数=[94, 43, 67, 217, 70, 217, 217, 78]，首次完成=8/8，未完成=0，bad=0，f0/f1/帧范围=[391467, 391683]/[391468, 391683]/[1, 216] 且 frame_local1=f1-391467；接触力 shape=[217, 8, 9, 4, 3] max|Fz|=1487.8；solver nefc=[23, 147] niter=[1, 10] overflow_max=1536
- 缓存：{'total_metadata_loads': 815, 'hits': 814, 'misses': 1, 'lossless_verified': True, 'raw_sha256': '8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d', 'canonical_equal': True}；patch_proof={'upstream_sha256': '9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e', 'strip_equals_original': True}

### H0_3000
- errors=[]；E output_validation={'ok': True, 'errors': [], 'n_errors': 0}；checkpoint 双哈希匹配=True/True
- 初态：相位=[0.0] 帧本地=[0] sidecar=[0] 全局帧=[391467] clip=[831]；关节扰动 max/σ=0.0994/0.0545 rad；根部 xy/z max=0.0457/0.0067 m；重置统计 [32.0, 11.0, 2.0, 0.0]
- 扰动：odo_drift σ=0.0305 xy_max=0.0499 delay=[0.05869472771883011, 0.0915321335196495]；xi_dyn σ=0.5784；actuator_lag=[0.0, 4.0]；obs noise 最大值均≤规定界：True；动作噪声 σ/关系 diff=1.0051/0.0
- 轨迹：active0全真=True，各环境步数=[48, 48, 48, 49, 48, 48, 48, 48]，首次完成=8/8，未完成=0，bad=0，f0/f1/帧范围=[391467, 391515]/[391468, 391516]/[1, 49] 且 frame_local1=f1-391467；接触力 shape=[49, 8, 9, 4, 3] max|Fz|=942.1；solver nefc=[23, 127] niter=[1, 10] overflow_max=1536
- 缓存：{'total_metadata_loads': 815, 'hits': 814, 'misses': 1, 'lossless_verified': True, 'raw_sha256': '8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d', 'canonical_equal': True}；patch_proof={'upstream_sha256': '9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e', 'strip_equals_original': True}

### H0_30000
- errors=[]；E output_validation={'ok': True, 'errors': [], 'n_errors': 0}；checkpoint 双哈希匹配=True/True
- 初态：相位=[0.0] 帧本地=[0] sidecar=[0] 全局帧=[391467] clip=[831]；关节扰动 max/σ=0.0994/0.0545 rad；根部 xy/z max=0.0457/0.0067 m；重置统计 [32.0, 14.0, 2.0, 0.0]
- 扰动：odo_drift σ=0.0305 xy_max=0.0499 delay=[0.05869472771883011, 0.0915321335196495]；xi_dyn σ=0.5788；actuator_lag=[0.0, 4.0]；obs noise 最大值均≤规定界：True；动作噪声 σ/关系 diff=1.0048/0.0
- 轨迹：active0全真=True，各环境步数=[48, 49, 49, 46, 48, 49, 46, 46]，首次完成=8/8，未完成=0，bad=0，f0/f1/帧范围=[391467, 391515]/[391468, 391516]/[1, 49] 且 frame_local1=f1-391467；接触力 shape=[49, 8, 9, 4, 3] max|Fz|=1961.1；solver nefc=[23, 119] niter=[1, 10] overflow_max=1024
- 缓存：{'total_metadata_loads': 815, 'hits': 814, 'misses': 1, 'lossless_verified': True, 'raw_sha256': '8397b2b1dd58a6a7e0e967cb2f25d9a39ae4e97cae9799b64b8d9cbbe3ec000d', 'canonical_equal': True}；patch_proof={'upstream_sha256': '9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e', 'strip_equals_original': True}

## 预算/竞争/边界
- orchestrator ledger：`artifacts/A831/B/eval/eval_sequence_ledger.json`；summary：`artifacts/A831/B/eval/sequence_summary.json`；日志：`artifacts/A831/B/eval/logs/orchestrator.log`。
- 每节点前状态门与 Orca 检查：{'state_gate_before_A831_1000': {'ok': True, 'reason': 'ok', 'elapsed_s': 38.7406210899353, 'status': 'RUNNING', 'pause_reason': '', 'quota_exhausted_agent': None, 'a831_gpu_limit_s': 9360, 'a831_gpu_used_s': 7338.596836805344}, 'state_gate_before_A831_2000': {'ok': True, 'reason': 'ok', 'elapsed_s': 264.5866582393646, 'status': 'RUNNING', 'pause_reason': '', 'quota_exhausted_agent': None, 'a831_gpu_limit_s': 9360, 'a831_gpu_used_s': 7338.596836805344}, 'state_gate_before_A831_3000': {'ok': True, 'reason': 'ok', 'elapsed_s': 483.58729887008667, 'status': 'RUNNING', 'pause_reason': '', 'quota_exhausted_agent': None, 'a831_gpu_limit_s': 9360, 'a831_gpu_used_s': 7338.596836805344}, 'state_gate_before_H0_3000': {'ok': True, 'reason': 'ok', 'elapsed_s': 716.4868814945221, 'status': 'RUNNING', 'pause_reason': '', 'quota_exhausted_agent': None, 'a831_gpu_limit_s': 9360, 'a831_gpu_used_s': 7338.596836805344}, 'state_gate_before_H0_30000': {'ok': True, 'reason': 'ok', 'elapsed_s': 936.8922297954559, 'status': 'RUNNING', 'pause_reason': '', 'quota_exhausted_agent': None, 'a831_gpu_limit_s': 9360, 'a831_gpu_used_s': 7338.596836805344}} / {'orca_check_before_A831_1000': {'ok': True, 'reason': 'ok'}, 'orca_check_before_A831_2000': {'ok': True, 'reason': 'ok'}, 'orca_check_before_A831_3000': {'ok': True, 'reason': 'ok'}, 'orca_check_before_H0_3000': {'ok': True, 'reason': 'ok'}, 'orca_check_before_H0_30000': {'ok': True, 'reason': 'ok'}}。
- GPU 前后（容器外 593MiB 进程仅记录未干预）：before={'ok': True, 'compute_apps': ['964562, [Not Found], 593 MiB'], 'gpu': ['0, NVIDIA GeForce RTX 4090, 674 MiB, 24564 MiB, 2 %']} after={'ok': True, 'compute_apps': ['964562, [Not Found], 593 MiB'], 'gpu': ['0, NVIDIA GeForce RTX 4090, 674 MiB, 24564 MiB, 3 %']}。
- 证据完整性：{'eval_tracker_sha256': '9a562aa50b9d82c47ff3f477d1f917ac5625a81227827d44195b49448d58d46e', 'metadata_hook_sha256': 'b1642e61c8f2e552e0125f456fbadd578112870461fdef535d0bf594a9a557ae', 'E_script_sha256': 'cd98bc6eba13fdfca0e3360b61c4c6acd558d999abb9a01fdf03c29e3de37ead', 'A831_weights_hashes_match': True, 'H0_weights_hashes_match': True, 'B_preflight_source_hashes_current': {'match_preflight': True, 'changed': [], 'current_hashes': {'hook/a831_lock.py': 'bb382dfb4d392c62bbb7ceef3059d7aff42af9c06b5403999d3a0b674ca07f78', 'hook/sitecustomize.py': '69820dfe70830b33dc023485a7e8586c7632a0141b46e0cb25c0e6e8a4182a02', 'cpu_preflight.py': 'b4371adea4362ba10877cc99c4ee1fc07217c14ad6d3e692354f3a88f6b5a6d0', 'tests/hook_selftest.py': '7cfc412b65848f0d2444b67b97e2fec5e95e606e96b4ab8e67dbd5e2c5ca0a5e', 'tests/parity_worker.py': '65be5917a36a49a976644bce5c4833661e2ace21f6e20e5075b83317fc443db5', 'tests/failure_worker.py': '0bb7ab1b8d192f183f93e83a958586a6aa6c4ec55ba2a1606c1b2588ce75ac7d', 'tests/user_code_probe.py': '2f03cb2d4f3f719d16117c2f17abfc49c3e2839afa7393a712ebd2849c690294', 'a831_launch.py': 'e4d0583633b3f1e1cb291092135f209dd9c716d953488b26554d58a39799488d', 'monitor_a831.py': 'e8fe79509b5cedbaddda3a2bac28f0d555d064593d91feb3ea41aa46ba7faba7', 'tests/monitor_selftest.py': 'e00324592f4177a66f3a15083b225825b295c1349b4851e8ab33552bad76f980', 'tests/budget_stop_selftest.py': '580e8f2c3f659e0dfa1ea140dc974d8d874931eb0436750a2e4d950ce6a3b3ac'}}}。
