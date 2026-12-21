# Phase 1 已见评估清单（seed 42）

这是训练集上的固定清单。数据包没有划分出留出测试集。固定集合从 863 条已见动作里，按 `metadata/categories.yaml` 的 28 个目录、每个目录最多 2 条抽出。选择器是 CPython `random.Random(42)`，类别顺序与该文件一致，类内候选按 `motion_id` 升序。`motion_id` 是 `metadata.yaml` 里 `motion_files` 的 0 起始下标，也是加载器的动作序号。

固定集合 55 条，覆盖 28 类，每类 1 到 2 条。`motions/jumping/gaps` 只有 1 条，所以总数是 55 而不是 56。全量配对是 863 条动作对 815 块地形，见 `pairings_863.json`。

## 重置与随机化

固定集合和全量评估用同一套 robust 条件。评估脚本在构建完整场景之后才按片段名过滤，地形网格仍是 815 块。每条从相位 0 开始，不走 return bin，相位 0 也不做 LegalStarts 吸附。重置噪声、启动时的动力学随机化、里程计扰动、动作延迟和观测噪声都保留。动作噪声是网络输出上的 N(0, 0.1)，再截断到 [-20, 20]。每条 8 个环境各跑一次，只记每个环境的第一次结束。并行度 128，每批 16 条。

名单和随机数都用 42，但是两条不同的路径。名单由 `random.Random(42)` 在准备阶段抽好。正式评估要走 `scripts/p1eval_select.py --execute`：进程以 `PYTHONHASHSEED=42` 启动，先给 `random`、NumPy 和 `torch.manual_seed` 播种，再把 `cfg.seed` 设为 42。环境构造时调用 `mjlab` 的 `seed_rng`，会再次播种这三处，并调用 `wp.rand_init`。直接运行 `python -m instinct_mj.scripts.acp.eval_tracker` 不会设置 `cfg.seed`。`seed_rng` 默认不打开确定性算法，MuJoCo Warp 本身也还不是完全确定的。上游 JSON 不写种子，包装器在 `--out` 旁边写 `.seed.json`。数值、终止项和这些局限写在 `conditions.json` 与 `reproducibility.json`。

## robust 成功判定

源码是 `InstinctMJ/src/instinct_mj/scripts/acp/eval_tracker.py`。robust 下一次结束要同时满足：

- 第一次结束来自 `dataset_exhausted` 或 `time_out`，且不是 `reset_terminated`，状态保持有限。这记为 survive。
- 结束时骨盆水平误差 < 0.5 米。
- 全程骨盆水平误差的最大值 < 1 米。
- 仅当 `clip_family(group) == get_up` 时，还要求结束时骨盆高度误差绝对值 < 0.1 米。
- strict 再要求九个接触连杆相对参考的最大高度偏差 < 0.35 米。

比较都是严格小于。未在 `--max-steps` 内结束的成员计入分母，不计入成功。按片段等权平均，再对类内片段等权。

当前 107 个 group 全部落到 `stepping`，`get_up` 片段数是 0。高度附加条件在这批数据上不会触发。`ground_recovery` 的 14 条组名是「起身与恢复」，评估器不会把它们当成 get_up。准备阶段没有改上游去补这个标签。

paper 分支的文档写了会去掉接触和水平终止，代码只关闭随机化、动作延迟和速度噪声。本次命令不用 paper。

默认 `--max-steps` 1500 只有 30 秒。最长片段是 `D0429_PKO015_parkour_run_05_Sk00_133`，2128 帧：按帧数/50 为 42.56 秒，按 (frames-1)/50 为 42.54 秒、2127 个控制间隔。准备好的命令使用 2500，两条口径都盖得住。

## 可用输出与缺项

每条动作的原生字段够做 28 类等权成功率。`clips[]` 里有 `clip`、`episodes`、`survive`、`success`、`strict_success`、`label_agreement`，另有可选的 `unfinished` 和 `max_xy_median`。`max_xy_episodes` 按动作名另存一份全程水平误差。863 个动作名和 863 个路径都互不重复，所以用 `clip` 对 `motion_name` 不会把同名片段并错。`scripts/p1eval_aggregate.py` 按 `category_directory` 汇总，并原样保留原生 `family`。

不够拆回 28 类的是 `final_xy_median` 和 `ended_by`：它们只挂在 family 上，而这里的 family 全部是 stepping。原生 JSON 也没有种子、阈值、地形编号、类别，以及逐回合的成功位。打印里的终止原因占比和显存峰值不进 JSON。get_up 高度条件在本数据上为空。评估噪声不是训练时的逐关节缩放噪声。`time_out`（含 illegal reset）会计入 survive。

## 全量统计

动作 863，地形 815，类别 28，group 107。帧数合计 400135，与元数据一致。时长按 (frames-1)/50 合计 7985.44 秒，元数据 7985.44 秒，差 0.0 秒。最短 1.78 秒，中位 8.24 秒，p90 15.624 秒，最长 42.54 秒。被复用的地形 33 块，单块最多 5 条动作，未引用地形 0。

| 类 | 条数 | 帧 | 地形 | 固定 motion_id |
|---|---:|---:|---:|---|
| `motions/balance_beams` | 12 | 6588 | 12 | 540, 815 |
| `motions/climbing` | 49 | 37415 | 49 | 5, 335 |
| `motions/ground_recovery` | 14 | 5391 | 14 | 209, 214 |
| `motions/jumping/from_platform` | 18 | 3404 | 18 | 819, 822 |
| `motions/jumping/gaps` | 1 | 221 | 1 | 761 |
| `motions/jumping/hurdles` | 22 | 7381 | 22 | 779, 786 |
| `motions/jumping/onto_platform` | 10 | 1991 | 10 | 829, 834 |
| `motions/jumping/precision` | 10 | 4221 | 10 | 118, 347 |
| `motions/ladder_climbing` | 11 | 5189 | 11 | 29, 89 |
| `motions/low_clearance/crawling` | 33 | 26068 | 33 | 589, 615 |
| `motions/low_clearance/crouching` | 16 | 7362 | 16 | 580, 595 |
| `motions/obstacle_crossing/obstacles` | 168 | 88154 | 168 | 274, 845 |
| `motions/obstacle_crossing/speed_crossing` | 17 | 8640 | 17 | 258, 392 |
| `motions/parkour_sequences` | 9 | 12223 | 9 | 562, 565 |
| `motions/precision_stepping/gaps` | 39 | 9082 | 39 | 616, 667 |
| `motions/precision_stepping/narrow_boards` | 36 | 11006 | 36 | 720, 726 |
| `motions/precision_stepping/pallets` | 14 | 3877 | 10 | 789, 791 |
| `motions/precision_stepping/platforms` | 13 | 3087 | 13 | 626, 674 |
| `motions/precision_stepping/stepping_stones` | 60 | 13131 | 58 | 641, 642 |
| `motions/ramps` | 30 | 22186 | 30 | 512, 521 |
| `motions/rolling` | 9 | 2323 | 9 | 853, 857 |
| `motions/sliding` | 2 | 472 | 2 | 858, 859 |
| `motions/stairs` | 61 | 31637 | 54 | 249, 449 |
| `motions/steps/ascent` | 41 | 17684 | 40 | 15, 92 |
| `motions/steps/descent` | 6 | 1471 | 6 | 10, 45 |
| `motions/transitions` | 18 | 14228 | 18 | 389, 430 |
| `motions/vaulting` | 140 | 53730 | 106 | 246, 364 |
| `motions/walking_running` | 4 | 1973 | 4 | 99, 567 |

## 固定 55 条

下表顺序是评估器的顺序：`motion_id` 升序。分类依据见每行的目录和 group。评估器族全部是 stepping。重置与随机化都是上一节的 robust 条件。

| motion_id | 动作名 | terrain_id | 目录 | group | 帧 |
|---:|---|---:|---|---|---:|
| 5 | `right_45_walk0.6s_step1.2s` | 8 | `motions/climbing` | 攀爬 | 795 |
| 10 | `box_down__cross_down_paper_v00` | 18 | `motions/steps/descent` | 下台阶 | 476 |
| 15 | `run_right_90_1.5s_step1.0s` | 33 | `motions/steps/ascent` | 上台阶 | 485 |
| 29 | `ladder_60__variety_tilt4_115010` | 64 | `motions/ladder_climbing` | 爬梯 | 600 |
| 45 | `box_down__zc2_s1_000398` | 94 | `motions/steps/descent` | 下台阶 | 100 |
| 89 | `ladder_900217__topout` | 160 | `motions/ladder_climbing` | 爬梯 | 319 |
| 92 | `run_right_90_0.9s_step1.0s` | 166 | `motions/steps/ascent` | 上台阶 | 476 |
| 99 | `pallets__BG-Normal-Walking-00435_m06` | 180 | `motions/walking_running` | 行走与跑步 | 601 |
| 118 | `EEI_Precision_Jump_00001` | 204 | `motions/jumping/precision` | 跳跃 | 548 |
| 209 | `flat_parkour__EEI_Kip_Up_00019` | 307 | `motions/ground_recovery` | 起身与恢复 | 414 |
| 214 | `ground_recovery__DB_Fall_and_Fall_Recovery_00158` | 312 | `motions/ground_recovery` | 起身与恢复 | 450 |
| 246 | `EEI_Two_Hand_Vault_00014` | 185 | `motions/vaulting` | 翻越 | 408 |
| 249 | `BEI_Going_Up_Stairs_Steps_00002` | 344 | `motions/stairs` | 楼梯 | 621 |
| 258 | `EEI_Speed_Crossing_00226` | 355 | `motions/obstacle_crossing/speed_crossing` | 越障 | 413 |
| 274 | `CTI_Obstacle_Crossing_00361` | 375 | `motions/obstacle_crossing/obstacles` | 越障 | 806 |
| 335 | `run_left_45_1.0s_step0s` | 454 | `motions/climbing` | 攀爬 | 605 |
| 347 | `EEI_Precision_Jump_00076` | 484 | `motions/jumping/precision` | 跳跃 | 402 |
| 364 | `EEI_Two_Hand_Vault_00215` | 193 | `motions/vaulting` | 翻越 | 402 |
| 389 | `ST_Action_Transition_00116` | 521 | `motions/transitions` | 动作转换 | 886 |
| 392 | `EEI_Speed_Crossing_00082` | 524 | `motions/obstacle_crossing/speed_crossing` | 越障 | 372 |
| 430 | `ST_Action_Transition_00260` | 560 | `motions/transitions` | 动作转换 | 702 |
| 449 | `BEI_Going_Up_Stairs_Steps_00019` | 575 | `motions/stairs` | 楼梯 | 623 |
| 512 | `D0429_PKO008_trapezoid_obstacle_ramp_04_Sk00_073` | 637 | `motions/ramps` | 斜坡 | 608 |
| 521 | `D0429_PKO009_trapezoid_obstacle_high_ramp_03_Sk00_082` | 646 | `motions/ramps` | 斜坡 | 940 |
| 540 | `D0429_PKO013_balance_beam_02_Sk00_113` | 665 | `motions/balance_beams` | 独木桥 | 559 |
| 562 | `D0429_PKO015_parkour_run_05_Sk00_133` | 687 | `motions/parkour_sequences` | 组合跑酷 | 2128 |
| 565 | `D0429_PKO015_parkour_run_09_Sk00_141` | 690 | `motions/parkour_sequences` | 组合跑酷 | 1007 |
| 567 | `paired_stones__BG-Normal-Walking-00435_m06` | 332 | `motions/walking_running` | 行走与跑步 | 601 |
| 580 | `deep_crouch` | 704 | `motions/low_clearance/crouching` | 蹲走 | 304 |
| 589 | `sideways_03` | 715 | `motions/low_clearance/crawling` | 侧向匍匐 | 374 |
| 595 | `turn_02` | 721 | `motions/low_clearance/crouching` | 低位转身 | 364 |
| 615 | `drop_crawl_rise_02` | 757 | `motions/low_clearance/crawling` | 伏地通过再起身 | 1151 |
| 616 | `multiterrain__gap_30cm_000_upright` | 816 | `motions/precision_stepping/gaps` | AME2 · 单窄沟 | 174 |
| 626 | `multiterrain__gap_46cm_010_upright` | 838 | `motions/precision_stepping/platforms` | AME2 · 错位落台 | 229 |
| 641 | `test_1__d90_g55_000_upright` | 852 | `motions/precision_stepping/stepping_stones` | AME2 · 梅花桩 | 220 |
| 642 | `test_1__d90_g55_012_upright` | 809 | `motions/precision_stepping/stepping_stones` | AME2 · 梅花桩 | 190 |
| 667 | `gap_single_38` | 875 | `motions/precision_stepping/gaps` | AME2 · 单窄沟 | 181 |
| 674 | `gap_offset_left` | 882 | `motions/precision_stepping/platforms` | AME2 · 错位落台 | 238 |
| 720 | `strip_width_width10_gap34cm` | 928 | `motions/precision_stepping/narrow_boards` | AME2 · 细横条 | 285 |
| 726 | `strip_alternate_width10_gap16-40-16-40cm` | 934 | `motions/precision_stepping/narrow_boards` | AME2 · 细横条 | 274 |
| 761 | `broad_jump_003__A362` | 975 | `motions/jumping/gaps` | BONES-SEED · 立定跳远·双脚跨沟 | 221 |
| 779 | `choreography1_injured_R_leg_001__A008__solid_low_wall` | 993 | `motions/jumping/hurdles` | BONES-SEED · 偏重一侧，慢步跨栏 | 378 |
| 786 | `avoid_obstacle_jump_run_ff_180_R_002__A502` | 1006 | `motions/jumping/hurdles` | BONES-SEED · 助跑跃障 | 111 |
| 789 | `pallets__d67_g64_001_upright` | 1009 | `motions/precision_stepping/pallets` | AME2 · 托盘 | 263 |
| 791 | `pallets__d67_g64_005_upright` | 1011 | `motions/precision_stepping/pallets` | AME2 · 托盘 | 276 |
| 815 | `walking_on_edge_ff_270_R_001__A410_beam35` | 1029 | `motions/balance_beams` | BONES-SEED · 窄梁·侧行 | 1335 |
| 819 | `jump_off_1m_R_104__A301` | 1033 | `motions/jumping/from_platform` | BONES-SEED · 高台正面·迈步下落 | 191 |
| 822 | `jump_off_50cm_R_001__A415` | 1036 | `motions/jumping/from_platform` | BONES-SEED · 低台背面·单脚后探落地 | 134 |
| 829 | `jump_on_50cm_R_002__A416` | 1043 | `motions/jumping/onto_platform` | BONES-SEED · 低箱·单步起跳上箱 | 155 |
| 834 | `box_jump_on_180_003__A362` | 1048 | `motions/jumping/onto_platform` | BONES-SEED · 上箱·39 cm·短摆臂上低箱 | 172 |
| 845 | `neutral_avoid_obstacle_bend_down_jog_ff_180_R_001__A542` | 1059 | `motions/obstacle_crossing/obstacles` | BONES-SEED · 跑动俯身过低障 | 215 |
| 853 | `jump_to_shoulder_roll_R_101__A416` | 1067 | `motions/rolling` | BONES-SEED · 中台前跳接肩滚·91厘米 | 192 |
| 857 | `side_roll_R_001__A304` | 1071 | `motions/rolling` | BONES-SEED · 侧滚过低障 | 273 |
| 858 | `stair_slide_down_R_002__A304` | 1072 | `motions/sliding` | BONES-SEED · 溜滑梯 | 261 |
| 859 | `stair_slide_down_R_101__A305` | 1073 | `motions/sliding` | BONES-SEED · 溜滑梯·分腿快滑后落地走出 | 211 |

## 命令

在项目根目录执行 `source scripts/setup_project_env.sh` 后，设置 `ACP_DATASET` 为完整数据包，`HOME` 为 `tmp/home`，再运行下面的上游模块。不要把数据换成四地形或 E10 子集。`--execute` 才会真正评估；本清单阶段没有运行它。

固定集合：

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh && export ACP_DATASET="$PROJECT_ROOT/datasets/raw/unitree_g1_parkour_94201b8e" && export HOME="$PROJECT_ROOT/tmp/home" && export PYTHONHASHSEED=42 && python scripts/p1eval_select.py --cohort fixed --checkpoint "$CKPT" --out "$OUT" --execute
```

全量 863：

```bash
cd /root/gpufree-data/ACP && source scripts/setup_project_env.sh && export ACP_DATASET="$PROJECT_ROOT/datasets/raw/unitree_g1_parkour_94201b8e" && export HOME="$PROJECT_ROOT/tmp/home" && export PYTHONHASHSEED=42 && python scripts/p1eval_select.py --cohort full --checkpoint "$CKPT" --out "$OUT" --execute
```

评估结束后按目录汇总，不改原生 JSON：

```bash
python scripts/p1eval_aggregate.py --eval "$OUT" --out "$OUT.by_category.json"
```

包装器只选择片段并传入 seed 42。`--execute` 才调用上游 `main`。默认只打印命令。成功判定的阈值仍是 robust 默认值。
