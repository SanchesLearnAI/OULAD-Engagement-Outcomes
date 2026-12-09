# OULAD「Same Engagement, Different Outcomes」项目梳理

> 交付对象：想快速理解这个项目在做什么、怎么搭的、结果如何的人。
> 依据：仓库现有代码（`src/`、`stages/`、`scripts/`）、冻结配置、最终全量 run `run-20261104T045841Z-4f3088` 的 `run.jsonl` / `stage.json` / `outputs/tables` / `outputs/figures`，以及 `Report.tex`。
> 本文所有数字均从产物文件复核得到，未手工输入；与报告不一致或需要限定口径处已单独标注。

- 项目：Group 9 课程项目（数据挖掘导论）
- 数据：OULAD（Open University Learning Analytics Dataset，UCI #349）
- 单位：一条**选课记录** `(code_module, code_presentation, id_student)`，不是唯一学生
- 主目标 T1：Pass/Distinction (=1) vs Fail (=0)，Withdrawn 排除后单独分析
- 冻结配置：`config/config.yaml`，SHA-256 `1719aea8…a90`
- 最终全量 run：`run-20261104T045841Z-4f3088`（505 事件，`validate_run.py` 0 errors / 0 warnings）
- 仿真 run：`sim-20261104T045540Z-16a462`（513 事件，同样 0 / 0）

---

## 1. 一句话理解这个项目

> 在**同一门课、同一届、早期点击量相似**的学生里，比较最后 Pass/Distinction 与 Fail 的人**后来的点击如何随时间与资源类型变化**；并且用冻结配置、分组划分、泄漏断言、背景变量基线、负对照，去检验"行为结构到底有没有增量"这个假设。

它的价值不在"刷一个高 AUC"，而在于**设计可检查、负结果如实报告**：

1. 先审计数据里一个常见假设（退课后点击会停）——**不成立**，于是修改队列定义；
2. 用 CEM 把"早期参与相似"做成可验证的匹配（平衡表 + 共同支撑）；
3. 用 M0→M5 阶梯 + 背景变量基线 M-1/M0c/M1c 分离"行为增量"与"人群背景"；
4. 换划分（GroupKFold / 时间外推 / 留一课程）与负对照，明确哪些结论撑不住；
5. 把上述全部固化成 S00–S12 可复现管道 + 哈希校验。

---

## 2. 架构图

### 2.1 总体架构（分层）

<img src="docs/architecture/01_architecture.svg" alt="项目总体架构" width="100%">

文件：`docs/architecture/01_architecture.svg`

五层结构：

| 层 | 内容 | 关键约束 |
|---|---|---|
| ① 输入与契约 | OULAD 7 个 CSV、`config.yaml` + `config.sha256`、`02_contracts/` 三个 schema、`01_plan` / `03_evidence` | 配置改动必须写 `CHANGE_REQUEST.md` 并换 `run_id` |
| ② 工程骨架 | `scripts/run_stage.py`、`src/logging_utils.py`、`runs/<run_id>/` + `STATUS.json` | 单阶段执行、gate 顺序、只追加日志、原子状态 |
| ③ 数据层 | `data/interim/cache/*.parquet` → `master.parquet` → `features_c*.parquet` → `splits.json` | 每个中间产物只在对应阶段被写一次 |
| ④ 分析层 | S06 匹配 / S07 聚类 / S08 模型阶梯 / S09 分阶段更新 / S10 竞争风险 / S11 稳健性 | 三条主线互相独立，只共享特征表与划分 |
| ⑤ 交付与验证 | 38 张表、20 张图、Report/Poster/README/ZIP、`validate_run.py` | 每个 artifact 记 sha256，报告由代码生成而非手改 |

### 2.2 S00–S12 流水线与 gate 机制

<img src="docs/architecture/02_pipeline.svg" alt="S00-S12 流水线" width="100%">

文件：`docs/architecture/02_pipeline.svg`

gate 的四条实际语义（由 `scripts/run_stage.py` 实现）：

```startLine:101:endLine:127:scripts/run_stage.py
        if expected != cfg.sha256:
            print("E_ENV: config/config.yaml does not match config/config.sha256; "
                  "write CHANGE_REQUEST.md and start a new run_id", file=sys.stderr)
            return 3

    status = load_status()
    fresh = status is None or status.get("run_id") != run_id
    if fresh and args.stage != "S00":
        print(f"refusing {args.stage}: no STATUS.json for run {run_id}; start at S00",
              file=sys.stderr)
        return 3
    if not fresh:
        stages = status.get("stages", {})
        prev = STAGES[STAGES.index(args.stage) - 1] if args.stage != "S00" else None
        if prev and stages.get(prev, {}).get("status") not in ("pass", "warn"):
            print(f"refusing {args.stage}: {prev} is "
                  f"{stages.get(prev, {}).get('status', 'missing')}, not pass/warn",
                  file=sys.stderr)
            return 3
        if status.get("next_stage") != args.stage:
            print(f"refusing {args.stage}: STATUS.next_stage is "
                  f"{status.get('next_stage')}", file=sys.stderr)
            return 3
        if stages.get(args.stage, {}).get("status") in ("pass", "warn"):
            print(f"refusing {args.stage}: already "
                  f"{stages[args.stage]['status']} for this run; use a new run_id",
                  file=sys.stderr)
            return 3
```

- **哈希先行**：配置与 `config.sha256` 不符直接退出（返回码 3），不允许"边跑边改参数"；
- **顺序约束**：`STATUS.next_stage` 必须等于要跑的阶段；
- **一次成型**：同一 `run_id` 下已 pass 的阶段拒绝重跑，改代码必须换 `run_id`；
- **失败不静默**：`Stage.finish()` 在异常路径上也会落 `stage_json` + `STATUS`（`blocked` 结构含 `reason`、`log_seq`、`error_type`）。

每个阶段产出三件套：`runs/<id>/stages/Sxx.stage.json`（checks / metrics / artifacts）、`runs/<id>/handoff/Sxx.md`（人读交接）、`run.jsonl` 里的事件流。`NEXT_STAGE_MUST_NOT` 还写明了"下一阶段不许做什么"，例如 S06 之后不许写因果语言、S08 不许在测试集上调参。

### 2.3 研究设计：时间窗、泄漏边界、四种划分

<img src="docs/architecture/03_design.svg" alt="研究设计与泄漏控制" width="100%">

文件：`docs/architecture/03_design.svg`

---

## 3. 代码地图

```text
Introduction to datamining/
├── src/                      # 共享库（无阶段私有逻辑）
│   ├── config.py             # Config / Paths：按 mode 路由到 sim 或全量目录
│   ├── data.py               # KEY 定义 + parquet 读取（唯一数据入口）
│   ├── windows.py            # W1/W2 边界、first_tma 回退规则
│   ├── cohort.py             # 主表、三套标签、退课审计、分层抽样
│   ├── features.py           # 窗口特征、特征族、M0–M3 选择器、M4 分数特征
│   ├── splits.py             # grouped / GroupKFold / temporal / LOMO
│   ├── matching.py           # CEM、SMD、ATT 权重、聚类 bootstrap、E-value
│   ├── clustering.py         # PCA、k-means、bootstrap 稳定性、共识矩阵
│   ├── modeling.py           # 模型工厂、阈值选择、指标、校准、bootstrap CI
│   ├── survival.py           # 长表、累积发生率、landmark Cox
│   ├── robustness.py         # 规格曲线、PSM、分层、Cramér's V
│   ├── validate.py           # run 校验器
│   ├── logging_utils.py      # RunContext / Stage / STATUS / handoff（439 行）
│   └── reporting.py          # Report/Poster/README 生成（1,597 行，最大文件）
├── stages/s00…s12*.py        # 13 个阶段，每阶段一个 run(ctx, st)
├── scripts/run_stage.py      # 单阶段执行器（gate 实现）
├── scripts/validate_run.py   # 校验入口
├── config/                   # config.yaml + config.sha256
├── 02_contracts/             # log_event / status / config 三份契约
├── 01_plan/                  # Runbook、修订指南、研究计划 HTML
├── 03_evidence/              # deep-research 证据（32 确认 / 10 驳回 / 8 未核验）
├── comparison/branches/      # 其他分支快照（main / TMA / oliver）
├── release/                  # 两次封存产物 + SEAL.md（哈希与提交）
├── runs/                     # 27 个历史 run（只追加）
├── outputs/{tables,figures}  # 正式产物；outputs/sim 为仿真产物
├── tests/                    # 9 个单测（特征泄漏、窗口边界、划分、日志）
└── Report.tex / Poster.tex   # 由 S12 生成（改文字要改 reporting.py）
```

代码量分布：`reporting.py` 1,597 行 > `s08_models.py` 552 > `logging_utils.py` 439 > `features.py` 432 > `s11_robustness.py` 427；全项目 Python 约 7.5k 行。

一个容易踩的坑：`Report.tex` / `Poster.tex` / `README.md` 是 **S12 由 `src/reporting.py` 生成**的。手改 `.tex` 会在下次 S12 被覆盖；要改措辞必须改生成器。

---

## 4. 数据与队列

### 4.1 原始表

| 表 | 行数 | 说明 |
|---|---:|---|
| `courses.csv` | 22 | 7 个 module、22 个 presentation、课程周数 |
| `assessments.csv` | 206 | 测评元数据（type / date / weight） |
| `vle.csv` | 6,364 | 站点 × 活动类型目录 |
| `studentInfo.csv` | 32,593 | 人口学 + final_result |
| `studentRegistration.csv` | 32,593 | 注册/退课日期 |
| `studentAssessment.csv` | 173,912 | 提交记录（含 score、is_banked） |
| `studentVle.csv` | 10,655,280 | 日级点击（含负日期） |

关键审计结论（S01 / S02 / S04）：

- 缺失标记是 `?`，不是空串 → 全部 `na_values=["?"]`；
- 点击日期范围 `−25 … 269`，**负日期 669,430 行（6.91%）**，主分析排除（`pre_start: exclude`）；
- quiz / externalquiz 站点排除，共 **965,483 行（9.06%）**；
- `first_tma` 有 **3 个 presentation 缺失**；22 个中 **15 个首个加权 TMA ≤ day 28**，按规则回退到固定 W2 = 28–55；其余 4 个用 `first_tma − 1`；
- 最终结果分布：Pass 12,361 / Withdrawn 10,156 / Fail 7,052 / Distinction 3,024。

### 4.2 三套标签与队列

| 目标 | 定义 | n | 正类比例 |
|---|---|---:|---:|
| T1（主） | Pass/Distinction = 1，Fail = 0，Withdrawn 剔除 | 22,437 | 68.6% |
| T2（敏感性） | Pass/Distinction = 1，Fail + Withdrawn = 0 | 32,593 | 47.2% |
| T3（竞争风险） | Pass/Dist / Fail / Withdrawn 三分类 | 32,593 | 47.2 / 21.6 / 31.2% |

### 4.3 Withdrawn 审计（项目里最重要的一次"先验证再假设"）

原假设：退课学生在 `date_unregistration` 之后就不再点击，因此可以按退课日期过滤队列。审计结果：

| 指标 | 值 |
|---|---:|
| 有退课日期的选课记录 | 10,072（其中 Withdrawn 10,063、非 Withdrawn 9） |
| 退课后仍有点击的**学生数** | **1,272** |
| 退课后的点击行 | **29,440** |
| 退课后的点击量 | 98,745 |
| 这些行的占比 | 3.09% |
| 个人最多退课后点击 | 2,019 |
| 无 `date_unregistration` 的 Withdrawn | **93** |
| 负的退课日期 | 2,678 |

结论与设计决策：

1. **主队列不按退课日期过滤**（`at_risk_at_cutoff: false`），T1 在任何 cutoff 下都是 22,437；
2. "at-risk 队列"只作为 S09 的敏感性分析（`at_risk: true`），两套结果并列报告；
3. Withdrawn 保持独立类别：T3 三分类 + Aalen–Johansen 累积发生率 + landmark Cox，不折进 Fail。

这条审计同时解释了一个陷阱：若按退课日期过滤，会**在特征里制造"未来信息"**（把后期还在点击的人删掉），也会让 T1 样本随 cutoff 缩水。

---

## 5. 方法

### 5.1 时间窗

```
W1 = [0, 27]
W2 = [28, min(55, first_tma − 1)]，若 first_tma ≤ 28 则回退 [28, 55]
cutoff ∈ {7, 14, 21, 28, 35, 42, 49, 56}
```

实现要点（`src/windows.py` + `src/features.py`）：W1 对所有 presentation 相同；W2 终点**按 presentation 各自计算**，所以 cutoff ≥ 35 时特征按 `w2_end_eff` 分组构建再合并 —— 这也意味着 W2 的"长度"随课程不同而不同，delta 特征（`d_clicks` 等）不是严格同口径的时间比较。

### 5.2 泄漏控制（六道闸）

| 闸 | 做法 | 落地证据 |
|---|---|---|
| 窗口隔离 | `build_features` 只收 `date < cutoff` 与 `date_submitted < cutoff` | 返回 `max_date_seen`，S04 断言 `< cutoff` |
| 列名守卫 | 列名含 score / is_banked / final_result / unregistration 即失败 | `info["forbidden_columns"]` |
| 分组划分 | 一律按 `id_student`；temporal / LOMO 还剔除跨侧学生 | S05 四个 overlap 检查必须为 0 |
| 分数隔离 | M4 单独读 `features_scores_c28.parquet`，标注 UPPER BOUND | S08 `no_score_features_M*` |
| 数值体检 | day-28 grouped-CV ROC > 0.90 直接 `E_LEAK` 中止 | 实际 0.7246 |
| 负对照 | 随机标签 / pre-start / 未来窗 / 复读生 | `t11_negative_controls.csv` |

```startLine:250:endLine:257:src/features.py
    v = vle[vle["date"] < cutoff].copy()
    if pre == "exclude":
        v = v[v["date"] >= 0]
    elif pre == "clip":
        v.loc[v["date"] < 0, "date"] = 0
    elif pre == "feature":
        # pre-start clicks are a separate sensitivity feature, never in windows
        pre_rows = v[v["date"] < 0]
```

```startLine:350:endLine:356:src/features.py
    # strict-feature guard
    forbidden = [c for c in out.columns if any(t in c.lower() for t in
                                               ("score", "is_banked", "final_result",
                                                "date_unregistration", "unregistration"))]
    info["forbidden_columns"] = forbidden
    return out, info
```

### 5.3 特征

8 个 cutoff × 40（仅 W1）到 164 列（W1 40 + W2 116 + delta 8），7 个族：

| 族 | 代表特征 |
|---|---|
| volume | `clicks_total/log1p`、`clicks_per_week`、`clicks_per_active_day`、`max_week_clicks`、`weekly_std` |
| breadth | `active_days`、`n_sites`、`n_activity_types`、`active_weeks` |
| regularity | `daily_cv`、`max_gap`、`longest_streak`、`day_phase_entropy` |
| composition | `entropy_activity`、`gini_activity`、`share_{resource,subpage,oucontent,url,forumng,…}` |
| timing | `last_7d_share`、`clicks_last_48h`、`days_since_last_click`、`first_click_day`、`week_slope` |
| assessment | `submissions`、`on_time_share`、`late_submissions`、`mean_lead_days`、`days_since_last_submission` |
| change | `d_clicks`、`d_clicks_ratio`、`d_active_days`、`d_entropy_activity`、`d_clicks_per_week`、`d_week_slope`、`accel_clicks_per_week`、`d_submissions` |

零点击不是缺失：`w1_clicks_total = 0` 的样本给出"从未点击"的语义默认值（`days_since_last_click = 窗口长度+1`、`first_click_day = −1`），避免 0 被读成"今天刚点过"。day 28 时 T1 零点击占比 4.2%，全队列 14.4%。

### 5.4 划分

| 划分 | 构造 | train / test | 用途 |
|---|---|---|---|
| main | `GroupShuffleSplit` 60/20/20 | 13,437 / 4,492（val 4,508） | 主结论；阈值只在 val 上选 |
| GroupKFold ×5 | 5 折 group-aware | 约 17,950 / 4,488 | 随机划分下的内部对照 |
| temporal | 2013B+2013J → 2014B+2014J | 9,158 / 12,625 | 跨届外推 |
| LOMO ×7 | 留一 module | 16.8k–21.8k / 622–5,521 | 跨课程外推 |

时间外推与 LOMO 都做了"学生去重"：把同时出现在测试侧的学生从训练侧删掉（`src/splits.py` 51–69 行），因此这两个划分的 train 不是简单的按 presentation / module 切。

### 5.5 匹配（CEM）

```startLine:88:endLine:96:src/matching.py
def cem(df: pd.DataFrame, config: dict, max_levels: int = 5,
        match_vars=None, click_bins=None, active_edges=None,
        entropy_bins=None):
    """Return matched frame with ATT weights, balance rows and attempt log."""
    match_vars = list(match_vars or MATCH_VARS)
    attempts = []
    chosen = None
    for level in range(max_levels):
```

- 精确层：`code_module × code_presentation`（22 个呈现内部比较）；
- 粗化层：`w1_clicks_log1p` 分位分箱（默认 10）、`w1_active_days` 固定边界 `[0,1,4,8,15,22,29]`、`w1_entropy_activity` 分位分箱（3）；
- 由细到粗 5 档，取第一个"匹配数 ≥ 30 且粗化层 |SMD| < 0.1"的档；
- 权重：treated = 1，control = 层内 `n_t/n_c`（ATT）；
- 平衡：在**设计变量（粗化箱）**上评 SMD，原始连续变量的 SMD 只作诊断；
- 区间：按 **stratum 做聚类 bootstrap**（1000 次），因为同层内样本不独立；
- E-value：对"W2 点击变化高于/低于中位数"的粗对比计算（口径问题见第 9 节第 1 条）。

### 5.6 聚类

W1 的 volume / breadth / regularity / composition → presentation 内 z-score → PCA 8 维（累计解释 **74.72%**）→ k-means（k = 2…8，n_init = 50）→ 300 次 bootstrap（每次重抽 ≤5000 点训练、对全样本预测）→ ARI 与 Hungarian 对齐后的最小簇 Jaccard。**选 k 的规则是"稳定性优先"**：mean ARI ≥ 0.60 的 k 中取 ARI 最大者，silhouette 只作 tie-break。

### 5.7 模型阶梯

```startLine:23:endLine:30:stages/s08_models.py
_MODELS = [
    ("M0", "logistic", "volume-only: log clicks + active days"),
    ("M1", "logistic", "M0 + breadth/regularity/composition"),
    ("M2", "logistic", "M1 + timing"),
    ("M3", "logistic", "M2 + assessment submission timing (no scores)"),
    ("M4", "logistic", "M3 + assessment scores (UPPER BOUND ONLY)"),
    ("M5", "histgb", "M3 features + HistGradientBoosting"),
]
```

另有三档背景基线，用来回答"行为结构是不是只是人口学的代理"：

- `M-1_context`：gender、age_band、highest_education、imd_band、disability、module、presentation、prev_attempts、studied_credits；
- `M0c` = context + M0；`M1c` = context + M1；
- 用**同一批 held-out 行**做 1,000 次配对 bootstrap 求 `M1c − M0c` 的 ΔPR-AUC / ΔROC-AUC。

训练细节：logistic 用 median impute + StandardScaler + `class_weight="balanced"`；HistGB 300 iter / lr 0.05 / 31 leaves / l2 1.0。阈值在 val 上取"precision ≥ 0.80 时 recall 最大"，达不到则回退 max-F1；测试集只用一次。

### 5.8 分阶段更新

- **cutoff 曲线**：8 个 cutoff 各自重训 M0–M3，同一组 train / val / test 行；
- **B1 stacking**：`[W2 特征, p_W1]` 再训 logistic，`p_W1` 由训练集内 5 折 GroupKFold 交叉拟合（避免"自己预测自己"）；
- **B2 offset**：`logit(p_W1)` 作固定 offset 的 binomial GLM，比较"无截距 / 有截距"取 Brier 更优者；
- 所有增量都用同一批 held-out 行的配对 bootstrap 给区间。

### 5.9 竞争风险

- T3 三分类 logistic（8 个 cutoff），报告每类 P / R / F1、macro-F1、log-loss；
- 累积发生率用 Aalen–Johansen 递推（`src/survival.py`），把 Withdrawn 当竞争事件；
- landmark Cox：L = 28 只用 W1 特征，L = 56 用 W1 + W2；队列限制为"L 时点仍在读、事件发生在 L 之后"；训练集拟合、测试集报 concordance。

### 5.10 稳健性

- **规格曲线**：37 个预测规格（cutoff × pre_start × min_w1_clicks × target × 特征层 × 模型）+ 3 种匹配方法 + 5 种 k 的 Cramér's V；
- **暴露定义**：只用点击 / 只用活跃天数 / 只用活动熵 / 三者一起，看 W2 差的方向是否稳定；
- **CEM 分箱网格** 7 种（click_bins 5 / 10 / 20、active 粗 / 细、entropy 2 / 4）；
- **负对照**：随机标签（应 ≈0.5）、pre-start only（正对照）、未来窗 56–83（安慰剂）、复读生结局（负对照结局）、非测评资源变化（负对照暴露）。

---

## 6. 结果

### 6.1 主模型阶梯（main held-out test，n = 4,492，正类 67.7%）

| 模型 | PR-AUC | ROC-AUC | Recall@P0.8 | Brier | 校准斜率 |
|---|---:|---:|---:|---:|---:|
| M0（量级） | 0.816 | 0.701 | 0.648 | 0.220 | 1.029 |
| M1（+广度/规律/构成） | 0.827 | 0.724 | 0.730 | 0.213 | 0.987 |
| M2（+时点） | 0.827 | 0.724 | 0.728 | 0.213 | 0.976 |
| M3（+提交时机） | **0.828** | **0.729** | 0.748 | 0.211 | 0.991 |
| M4（+分数，**仅上界**） | 0.843 | 0.744 | 0.785 | 0.207 | 0.931 |
| M5（M3 + HistGB） | 0.838 | 0.738 | 0.773 | 0.204 | 0.983 |

M2 相对 M1 几乎零增量（PR +0.0006 / ROC +0.0000）：**"时点"这一族在已有广度、规律、构成之后基本被吸收**，这是阶梯里最值得写进结论的一条。

### 6.2 外推：换划分后排序会变

| 模型 | GroupKFold PR / ROC | temporal PR / ROC | LOMO PR / ROC |
|---|---|---|---|
| M0 | 0.821 / 0.698 | 0.832 / 0.704 | 0.814 / 0.684 |
| M1 | 0.833 / **0.719** | 0.831 / **0.707** | 0.817 / **0.699** |
| M3 | 0.835 / 0.725 | 0.823 / 0.702 | 0.808 / 0.690 |
| M5 | 0.844 / 0.740 | 0.828 / 0.702 | 0.812 / 0.681 |

主测试集上 M5 最好，但 temporal / LOMO 上 M1 的 ROC 反而更高。**模型排序不稳定 → 不能拿随机划分的排名当部署依据。**

### 6.3 背景变量基线：行为增量接近 0（核心负结果）

| 模型 | PR-AUC | ROC-AUC | Recall | Brier | 校准斜率 |
|---|---:|---:|---:|---:|---:|
| M-1 context only | 0.783 | 0.657 | 0.368 | 0.230 | 0.906 |
| M0c = context + M0 | 0.853 | 0.761 | 0.805 | 0.199 | 1.000 |
| M1c = context + M1 | **0.854** | **0.766** | 0.821 | 0.196 | 0.957 |

配对 bootstrap（同一 4,492 测试行，1,000 次）：

- ΔPR-AUC = **+0.0013**，95% CI **[−0.0042, 0.0064]**（含 0）
- ΔROC-AUC = **+0.0055**，95% CI **[0.0006, 0.0099]**（不含 0，但量级很小）

解读：**从 0.783 到 0.853 的跳跃来自"点击总量"，不来自行为结构**；在背景变量之上，广度 / 规律 / 构成 / 时点 / 提交时机合起来只带来千分级的 PR-AUC。这条结果决定了整篇报告只能写 "qualified yes"。

### 6.4 匹配对比：分岔从第 3 周开始

CEM 结果：22,437 → **20,660**（treated 13,844 + control 6,816），1,338 个不一致层，共同支撑 **0.900**，未匹配 1,777。

| 指标 | Pass/Dist − Fail | 95% CI（stratum bootstrap） |
|---|---:|---|
| Δ clicks（W2 − W1） | **+37.56** | [30.34, 44.27] |
| Δ clicks 比值 | +0.527 | [0.383, 0.707] |
| Δ active days | **+1.72** | [1.51, 1.90] |
| Δ activity entropy | +0.032 | [0.023, 0.041] |
| Δ clicks/week | +9.39 | [7.54, 11.10] |
| Δ submissions | +0.130 | [0.098, 0.161] |
| W2 active days（水平） | +1.96 | [1.76, 2.15] |

平衡：粗化层 |SMD| = **0.000**（按构造精确），连续变量加权后 max |SMD| = **0.033**（active days），log 点击 0.007、熵 0.010；匹配前分别是 0.675 / 0.722 / 0.197。

周度轨迹（匹配层内，week 0–8）：

| week | diff（log1p clicks） | 95% CI |
|---:|---:|---|
| 0 | +0.047 | [−0.005, 0.094] |
| 1 | +0.093 | [0.048, 0.140] |
| 2 | +0.011 | [−0.027, 0.051] |
| **3** | **+0.139** | **[0.093, 0.183]** |
| 4 | +0.421 | [0.365, 0.474] |
| 8 | +2.085 | [1.994, 2.173] |

"首次稳定分离"的定义是**连续两周 CI 均 > 0**，结果是 **week 3**。而 week 3 落在 W1（0–27 天）内部 —— 这直接说明 "M1 总量相同" 只是近似，不是严格同轨迹。报告对此的表述要精确：**"same early engagement" 是近似成立，不是严格成立。**

### 6.5 聚类

- PCA 8 维，累计解释 74.72%；
- k = 2：mean ARI **0.913**，最小簇 Jaccard **0.810**，silhouette 0.235；
- k = 3：silhouette 更高（**0.249**）但 ARI 降到 0.870、最小 Jaccard 0.605；
- 按"稳定性优先"取 **k = 2**（14,173 / 13,712）。

| 簇 | 平均 W1 点击 | 活跃天数 | 站点数 | Distinction | Pass | Fail | Withdrawn |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0（低活跃） | 84 | 6.0 | 14.5 | 5.4% | 35.4% | **29.7%** | **29.6%** |
| 1（高活跃） | 391 | 15.8 | 31.4 | 16.3% | 52.0% | 15.6% | 16.1% |

诚实的读法：**k = 2 的划分本质上是"点击量高 / 低"**，簇间差异主要沿 volume 轴，而不是"学习风格"。Cramér's V = 0.292，属于中等关联；k 增大后不稳定性上升（k = 7 / 8 的最小 Jaccard 到 0）。所以聚类在这里的作用是**描述性画像 + 稳定性示范**，不是发现新类型。

### 6.6 分阶段更新

| cutoff | 7 | 14 | 21 | 28 | 35 | 42 | 49 | 56 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M3 PR-AUC | 0.799 | 0.815 | 0.823 | 0.828 | 0.836 | 0.836 | 0.838 | **0.862** |
| ROC-AUC | 0.671 | 0.702 | 0.724 | 0.729 | 0.742 | 0.743 | 0.746 | 0.779 |

day 56 相对 day 28：ΔPR = **+0.0335** [0.0250, 0.0430]。曲线单调，说明**观测窗口越长越准**，也说明"哪天给预警"本身是一个必须声明的设计选择。

更新策略（cutoff 56，同一 held-out 行）：

| 方法 | PR-AUC | Δ vs W1-only | 95% CI | Brier | 校准斜率 | 状态 |
|---|---:|---:|---|---:|---:|---|
| W1 only（M3 c28） | 0.828 | 0 | — | 0.211 | 0.990 | ok |
| W2 only | 0.861 | +0.0324 | [0.0199, 0.0438] | 0.193 | 0.992 | ok |
| All features c56 | 0.862 | +0.0335 | [0.0246, 0.0424] | 0.189 | 1.013 | ok |
| B1 stacking | **0.863** | **+0.0349** | [0.0235, 0.0457] | 0.191 | 1.008 | ok |
| B2 offset | 0.759 | −0.0692 | [−0.0831, −0.0539] | **0.304** | **0.051** | **failed_calibration** |

**B1 相比"直接用 W2 特征"只多 0.0014** —— stacking 的收益基本等于"拿到 W2 信息"本身，W1 概率的额外贡献很小。B2 是明确的失败规格（slope 0.05、Brier 0.30），报告把它放进附录当反例，而不是藏起来。

### 6.7 竞争风险

| 类别（day 28，held-out n = 6,508） | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Fail | 0.323 | 0.435 | 0.371 | 1,449 |
| Pass | 0.684 | 0.676 | 0.680 | 3,106 |
| Withdrawn | 0.663 | 0.507 | 0.575 | 1,953 |

macro-F1 = 0.542，log-loss = 0.928。**Fail 是最难的一类**（F1 只有 0.371），这与"Fail 与 Pass 的早期行为更接近、Withdrawn 反而更可分"的直觉一致 —— 退课的人点击少、长期低活跃；挂科的人往往"看起来在学，但没学成"。

累积发生率终点：Pass/Dist **0.472**、Fail **0.216**、Withdrawn **0.312**。用二分类把 Withdrawn 折进 Fail，会让约三成样本被归到一个机制完全不同的类里。

Landmark Cox 的 held-out concordance：Fail 0.662（L28）/ 0.660（L56），Pass 0.560 / 0.582，Withdrawn 0.572 / 0.557。**只有 Fail 方向有中等区分度**，Pass 接近 0.5，说明"预测谁不会挂"和"预测谁能拿 Distinction"是两件难度不同的事。

### 6.8 稳健性

预测规格（37 个，PR-AUC）：median **0.823**，range **0.651–0.862**，高于基线 0.828 的只占 **40.5%**。也就是说**中位数规格并不优于基线**，这条曲线本身就是"结论对分析选择敏感"的证据。

| 变化维度 | 结果 |
|---|---|
| 匹配方法 | CEM **+37.56** / PSM +7.77 / 分层 +33.24 |
| CEM 分箱网格（7 种） | +34.45 … +39.81（方向稳定） |
| 暴露定义 | 全部三项 +37.56；只点击 +36.16；只活跃天数 +25.17；**只熵 −27.62（符号翻转）** |
| quiz 站点纳入 | M1 −0.0008、M3 −0.0005（可忽略） |

**"只按活动熵匹配"会让 W2 点击差从 +37.6 变成 −27.6** —— 这是全项目最有说服力的一个"操作性定义决定结论"的例子。

负对照 / 诊断：

| 探针 | 指标 | 值 | 角色 |
|---|---|---:|---|
| 随机标签 | ROC | 0.530 | 泄漏体检（≈0.5，说明没有粗粒度 bug） |
| pre-start only | PR | 0.782 | 正对照（**不是 null**，开课前就有信号） |
| 未来窗 56–83 | PR | 0.861 | **安慰剂失败**（后期行为的持续性，不是泄漏测试） |
| 复读生结局 | ROC | 0.657 | 负对照结局（行为可能编码了背景） |
| 非测评资源 W2 变化 | PR / ROC | 0.752 / 0.593 | 负对照暴露（可能只是"通用参与度"） |

结论必须写清："这些不是 clean null，因此不能用来证明没有泄漏"。

### 6.9 子群与模块

- 模块级 PR-AUC 0.778（GGG）– 0.964（AAA，n = 114，标 low-n）；模块级 recall 最低 GGG 0.361；
- 22 个子群中 3 个 n < 200 被标 low-n；子群校准斜率 0.571–1.933、recall 0.653–0.929；
- 小样本子群的区间很宽，报告里只作"性能差异"描述，不作公平性结论。

---

## 7. 结论：三条能站住的、两条站不住的

**能站住**

1. **"点击总量"是入口不是解释**：把 context 放进来以后，行为结构的增量是千分级的（PR +0.001，CI 含 0）。
2. **Withdrawn 不能当缺失标签**：退课后仍有点击（1,272 人 / 29,440 行），三种结局机制不同，三分类下 Fail 的 F1 只有 0.371。
3. **随机划分会高估，且模型排序不稳**：GroupKFold 0.719 → temporal 0.707 → LOMO 0.699（M1 ROC）；主测试集上 M5 最好，外推时 M1 更好。

**站不住 / 只能算描述**

1. **"same early engagement"严格不成立**：匹配层内 week 3 就出现稳定分离（CI 不含 0），而 week 3 在 W1 内。
2. **匹配差异不能读成因果或方向稳健的效应**：E-value 1.555 偏低；换匹配方法量级差 5 倍；换暴露定义符号会翻转。

**还有一条元结论**：B2 失败、未来窗安慰剂失败、规格曲线中位数不优于基线 —— 这些负结果本身是项目的一部分，被写进表和附录，而不是被调参调掉。

---

## 8. 复现

```bash
# 0) 环境
python3 -m venv .venv && source .venv/bin/activate
pip install -r REQUIREMENTS.lock

# 1) 数据（UCI 公开包，约 44 MB）
mkdir -p data/raw/oulad
curl -L --fail --retry 3 -o data/raw/oulad/oulad.zip \
  "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
unzip -o data/raw/oulad/oulad.zip -d data/raw/oulad/

# 2) 先仿真再全量
make test                 # pytest -q（本项目 tests/ 为 9 passed，见第 9 节第 6 条）
make sim                  # S00–S12 on 500 enrolments
make validate             # 0 errors / 0 warnings
make full                 # S00–S12 on 32,593 enrolments
make validate RUN_ID=run-<id>
```

实际耗时（全量）：阶段内合计约 851 s，含间隙 872 s ≈ **14 分 32 秒**；最慢是 S08 模型 336 s、S07 聚类 271 s、S11 稳健性 111 s。

---

## 9. 读代码时额外核对出的几点（建议写进报告 / 答辩）

这些不是"错误"，但属于读代码才会发现的细节，容易被追问：

1. **E-value 的方向**：`e_value_rr` 对 RR = 0.873（高于中位 W2 变化 vs 低于）计算，先取倒数 1.145 再算 E = 1.555。也就是说这个 E-value 描述的是**"高 W2 变化 → 通过率更低"**这一粗对比，而不是 +37.6 点击的同层差异。原因很清楚：`d_clicks` 与 `w1_clicks_total` 的相关系数是 **−0.569**，无条件的"变化量中位数分组"会被 W1 基线水平支配（高 W1 的人自然回落更多），所以中位数分组给出的是"回归均值"的方向，而层内加权差给出的是 +37.6。**报告引用 E-value 时应限定它所对应的对比，否则会与主表看起来矛盾。**
   我复核时补了一个只在该层内排序的检查：按 `d_clicks` 的**层内百分位**分 5 组，通过率从 0.571（最低组）单调升到 0.761（最高组）；1,338 个不一致层里 70.7% 的层内差为正、中位 +19.3。这与 +37.56 的方向一致，说明矛盾只来自"跨层混在一起排序"，不是数据本身打架。

2. **加权与未加权的差别很大**：匹配后**未加权**的 W1 原始平均点击是 280（Pass）vs 149（Fail），加权后是 280.4 vs 273.5；三项匹配变量的加权中位数也完全一致（log1p 点击 5.2 / 5.2、活跃天数 11 / 11、熵 0.75 / 0.75）。CEM 的平衡是"加权后 + 粗化箱内"的平衡，raw 连续变量 SMD 只作诊断（0.033）。回答"匹配后两组点击量一样吗"时必须说明是加权口径。

3. **B1 的增益几乎全部来自 W2**：B1 0.8632 vs All-features 0.8618，只差 0.0014；而 W2-only 已经 0.8607。stacking 的价值主要是"把 W1 的先验带进 W2 模型"，而不是新信息。

4. **W2 长度不齐**：15 / 22 个 presentation 回退到 28–55，4 个用 `first_tma − 1`（最小 32 天）。`d_clicks`、`d_clicks_per_week` 因此混入了"窗口长度"差异；这也是为什么报告更愿意把 `d_active_days`（对长度不敏感）放在前面。

5. **匹配后的有效样本量远小于 20,660**：控制组权重最高 35，Kish ESS 约 **9,571**（控制侧约 2,893）。所以那些看起来很窄的 bootstrap 区间，实质信息量要按 ESS 打折理解。

6. **仓库里的 `comparison/branches/` 会污染 `pytest`**：在项目根目录跑 `python3 -m pytest -q` 会收集到三个分支快照里的测试，产生 **39 个 collection error**（缺 `oulad_analysis` 包）。正确做法是 `python3 -m pytest tests -q`（9 passed）。`Makefile` 里的 `make test` 就是裸 `pytest -q`，在当前目录结构下会失败 —— 这是一个真实、可复现的小坑。

7. **两套代码并存**：`comparison/branches/` + `release/tma-merged/` 里还有一条 TMA 两周设计的支线（`oulad_analysis/`，28 个 unittest；合并版 29 个）。它与 `src/` + `stages/` 不是同一套东西，读代码时不要混。当前根目录主线是 `src/` + `stages/` 的 S00–S12 管道。

8. **工作区没有 `.git`**：`comparison/` 与 `release/*/SEAL.md` 记录的提交（`e7cd98d`、`4dae3e3`、`cb31d48`）属于远端 `SanchesLearnAI/OULAD-Engagement-Outcomes`，本地这份是拷贝，不能直接 `git log` 复核。

---

## 10. 关键文件索引

| 想了解 | 看这里 |
|---|---|
| 阶段顺序与 gate | `01_plan/EXECUTION_SIMULATION.md`、`scripts/run_stage.py` |
| 契约与事件 schema | `02_contracts/log_event.schema.json`、`status.schema.json` |
| 冻结参数 | `config/config.yaml` + `config/config.sha256` |
| 泄漏断言 | `src/features.py`（240–356 行）、`stages/s04_features.py` |
| 划分与去重 | `src/splits.py`、`outputs/tables/t05_split_summary.csv` |
| 匹配与平衡 | `src/matching.py`、`outputs/tables/t06_balance.csv`、`t06_w2_differences.csv` |
| 轨迹分岔 | `outputs/tables/t12_trajectory_weekly.csv`、`outputs/figures/f12_trajectory_divergence.png` |
| 聚类稳定性 | `outputs/tables/t07_stability.csv`、`f07_consensus_matrix.png` |
| 模型与基线 | `outputs/tables/t08_model_metrics.csv`、`t08_context_metrics.csv`、`t08_context_delta.csv` |
| 分阶段与更新 | `outputs/tables/t09_cutoff_metrics.csv`、`t09_incremental.csv`、`t09_b2_failed.csv` |
| 竞争风险 | `outputs/tables/t10_class_metrics.csv`、`t10_cumulative_incidence.csv`、`t10_landmark_cox.csv` |
| 稳健性与诊断 | `outputs/tables/t11_specs.csv`、`t11_exposure_sensitivity.csv`、`t11_negative_controls.csv` |
| 运行证据 | `runs/run-20261104T045841Z-4f3088/`（`run.jsonl`、`stages/`、`handoff/`） |
| 报告与图表 | `Report.pdf`（16 页）、`Report.tex`、`Poster.pdf`、`src/reporting.py` |
| 其他分支与封存 | `comparison/BRANCH_COMPARISON.md`、`MERGE_GUIDE.md`、`release/*/SEAL.md` |
