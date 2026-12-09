# 项目架构总览（OULAD Two-Line Architecture）

> **AIAA 3111 Data Mining — Group 09**  
> **主题**：*Same Deadline, Different Persistence — Paired Behavioral Evidence and Early-Risk Modeling in OULAD*  
> **基准分支**：`TwoLine` (`956a254`)，整理分支：`chore/clean-twoline`

本文档梳理整个仓库的**双引擎代码架构**、**双线研究叙事（Line A / Line B）**、**数据治理边界**以及**交付物映射**。配合阅读：[README.md](../README.md)、[METHODS.md](../METHODS.md) 与 [研究故事主线](../research/STUDY_STORY_20261111.md)。

---

## 1. 系统全局架构

仓库围绕同一份公开数据集（UCI OULAD，7 张核心 CSV）采用**双引擎隔离架构**，将“探索与消融研究”和“冻结配置交付流水线”清晰解耦，并统一向下游输出论文报告、80×100 cm 矢量展板与答辩材料：

```mermaid
flowchart TB
    subgraph DATA["1. 单份数据源（Single Source of Truth）"]
        ZIP["data/oulad.zip (46.8 MB, Git 追踪)"]
        RAW["data/raw/*.csv (7 张表, ~464 MB, Git 忽略)"]
        LINK["oulad-sem/data/raw/oulad/* (相对符号链接, 0 额外体积)"]
        ZIP --> RAW
        RAW -. symlink .-> LINK
        ZIP -. symlink .-> LINK
    end

    subgraph ENGINE1["2A. 冻结交付流水线：oulad-sem/ (pytest 62 tests)"]
        CFG["config/config.yaml + config.sha256"]
        STAGES["门控阶段 S00–S12 (stages/s00..s12.py)"]
        SRC_CORE["src/ 核心框架 (8 模块: cohort, splits, validate...)"]
        SRC_TMA["src/tma/ 双周 TMA 内核 (8 模块: anchor, pairing, effects...)"]
        SIDECAR["scripts/explore_tma_*.py & verify_*.py"]
        CFG --> STAGES
        SRC_CORE --> STAGES
        SRC_TMA --> STAGES
        STAGES --> SIDECAR
    end

    subgraph ENGINE2["2B. 探索研究与消融：oulad_analysis/ + research/ (unittest 28 tests)"]
        OA["oulad_analysis/ (19 模块: assessment_node, tma_two_week, tma_click_clusters...)"]
        XGB["research/xgboost_noscore_20261112 & xgboost_score_20261111"]
        OA --> XGB
    end

    subgraph ARTIFACTS["3. 汇总证据与最终交付物"]
        RES["results/ (各轮次汇总 CSV/JSON/图表)"]
        OUT_SEM["oulad-sem/outputs/{tables,figures} + Report.pdf / Report_zh.pdf"]
        POSTER["poster/ (Poster_80x100cm.pdf + build_poster.py)"]
        PRES["presentation/ (路演讲稿 + 20 题答辩 Q&A)"]
        DOCS["docs/ (ARCHITECTURE.md, course/, reports/, archive/)"]
    end

    LINK --> ENGINE1
    RAW --> ENGINE2
    ENGINE1 --> OUT_SEM
    ENGINE1 --> RES
    ENGINE2 --> RES
    OUT_SEM --> POSTER
    RES --> POSTER
    OUT_SEM --> PRES
    POSTER --> PRES
```

---

## 2. 双线分析设计（Line A vs. Line B）

所有主结论均锚定于每门课每个开课批次（`code_module`, `code_presentation`）的**首个权重 > 0 的 TMA 截止日 $d$**，观察窗口对称划分为：
- **截止前 14 天（Pre-window）**：$[d-13, d]$
- **截止后 14 天（Post-window）**：$[d+1, d+14]$

```mermaid
flowchart LR
    COHORT["基准队列: 24,125 合格选课记录<br/>(19 个批次; 剔除未注册/提前退课/承接成绩)<br/>二分类主队列: 19,806 (Fail=6,092 / 30.8%)"]

    subgraph LINEA["Line A — 行为证据主线（配对持续性）"]
        PAIR["同批次 1:1 贪心无放回匹配<br/>条件: 截止后 14 天总点击差 ≤ 5%<br/>得到 4,768 对 Fail/Pass 配对"]
        FIND_A["核心发现 (Holm 校正):<br/>• 活跃天数更少 (-0.34 天)<br/>• 最长静默连续天数更长 (+0.52 天)<br/>• 第二周点击占比更低 (-3.6 pp)<br/>边界: 同步锁死前段点击+TMA成绩后剩余配对极少"]
        PAIR --> FIND_A
    end

    subgraph LINEB["Line B — 预测建模辅线（风险分层）"]
        M_NO["无成绩在线可部署模型 (16 特征)<br/>• Logistic M2: Fail AP = 0.6611<br/>• GPU XGBoost: Fail AP = 0.679 (ΔAP +0.0073 同 5 折)"]
        M_SC["含首次 TMA 成绩回顾上界 (非在线特征)<br/>• Logistic + Score / GPU XGBoost: Fail AP ≈ 0.720"]
    end

    COHORT --> PAIR
    COHORT --> M_NO
    COHORT --> M_SC
```

---

## 3. 仓库目录拓扑

| 目录 / 文件 | 职责定位 | Git 策略 |
|---|---|---|
| `Makefile` | 仓库统一入口：`make test` / `setup-data` / `sim` / `full` / `validate` / `poster` | 追踪 |
| `oulad-sem/` | **冻结交付流水线**：配置哈希锁定、S00–S12 门控阶段、JSON Schema 校验、中英报告生成（62 个 `pytest` 测试） | 代码与汇总表/图追踪；`data/`、`runs/`、临时构建包忽略 |
| `oulad_analysis/` | **探索与消融代码库**：TMA 节点构造、双周/三四周窗口、点击量簇、相对差距、提交时机、成绩交互等（DuckDB + pandas） | 追踪 |
| `tests/` | `oulad_analysis/` 的合成数据单元测试套件（28 个 `unittest`） | 追踪 |
| `research/` | 研究协议、综合报告、文献对照及 GPU XGBoost 双臂实验脚本（`xgboost_noscore_20261112/`、`xgboost_score_20261111/`） | 追踪 |
| `results/` | 按实验轮次归档的**汇总级** CSV / JSON / 图表（不含任何学生行级记录） | 追踪 |
| `data/` | `oulad.zip`（原始压缩包）+ `README.md`；解压后的 `data/raw/*.csv` 为本地单份源数据 | 仅追踪 `oulad.zip` 与 `README.md`；`data/raw/` 忽略 |
| `poster/` | 最终版 **80×100 cm 矢量展板**：`Poster_80x100cm.pdf` / `.svg` / `.html` / `_preview.png`、`build_poster.py` 及所依赖数据与矢量图 | 追踪（自包含，独立运行） |
| `presentation/` | 汇报路演讲稿（`Presentation_Script_Group09.md`）与答辩问答库（`Preset_QA_Group09.md`、`QA_Defense_20_Group09.md`） | 追踪 |
| `docs/` | 架构文档（`ARCHITECTURE.md` + `architecture/*.svg`）、课程原件（`course/`）、中文总结报告（`reports/`）与历史复核归档（`archive/`） | 追踪 |

---

## 4. 引擎一：`oulad-sem/` 冻结交付流水线详解

### 4.1 S00–S12 门控阶段清单

每个阶段由 `oulad-sem/scripts/run_stage.py` 驱动，读取上一阶段门控状态并输出 `runs/<run_id>/stages/Sxx.stage.json` 与 `handoff/Sxx.md`，最后由 `scripts/validate_run.py` 依据 `oulad-sem/docs/contracts/*.schema.json` 做 0-error / 0-warning 审计：

| 阶段 | 脚本 | 核心输入与输出 |
|---|---|---|
| **S00** | `stages/s00_acquire.py` | 环境快照 `env.json`、7 张原始 CSV 与 `oulad.zip` 的 SHA-256 清单 `manifest.json` |
| **S01** | `stages/s01_raw_audit.py` | 原始表转 Parquet 缓存、数据质量与活动类型审计表 `t01_*`、`f01_click_distribution.png` |
| **S02** | `stages/s02_master.py` | 锚定各批次首个正权重 TMA 截止日，构建 `master.parquet` 与队列流转/退课审计 `t02_*` |
| **S03** | `stages/s03_eda.py` | 结局分布、逐日点击剖面（`f03_daily_profile.png`）、提交时机统计 `t03_*` |
| **S04** | `stages/s04_features.py` | 工程化前后 14 天特征表 `features.parquet`（无成绩）与 `features_scores.parquet`（含成绩对照）、特征词典 `t04_*` |
| **S05** | `stages/s05_splits.py` | 5 折学生分组切分 `splits.json`（杜绝跨批次学生泄漏）、重叠审计 `t05_*` |
| **S06** | `stages/s06_matching.py` | 同批次 5% 容差 1:1 后段点击配对、平衡检查、Holm 校正主效应表 `t06_*`、`f06_primary_effects.png` |
| **S07** | `stages/s07_clustering.py` | 结局盲（outcome-blind）点击量与节奏聚类 `t07_*`、`f07_clusters.png` |
| **S08** | `stages/s08_models.py` | 逻辑回归 M0/M1/M2 模型阶梯、校准曲线、阈值规则、标签置换检验 `t08_*`、`f08_*` |
| **S09** | `stages/s09_sequential.py` | 多截点增量性能曲线 `t09_*`、`f09_cutoff_curve.png` |
| **S10** | `stages/s10_survival.py` | 四分类竞争风险与风险集分析（含 Withdrawn 单独刻画）`t10_*`、`f10_risk_set.png` |
| **S11** | `stages/s11_robustness.py` | 规格曲线、窗口敏感性、背景控制、重匹配抽样、异质性与点击量簇稳健性 `t11_*`、`f11_spec_curve.png` |
| **S12** | `stages/s12_package.py` | 汇总 `manifest_all.json`、生成并编译 `Report.pdf` / `REPORT.md` / `DATA_DOWNLOAD.md`、打包 `Group_09_Project.zip` |

### 4.2 活跃内部模块（清理后零死代码）

- **`oulad-sem/src/`（8 个核心模块）**：`config.py`（配置与 SHA-256 校验）、`data.py`（加载与模拟数据生成）、`cohort.py`（队列过滤）、`splits.py`（学生分组切分）、`modeling.py`（通用评估指标）、`logging_utils.py`（结构化 JSONL 审计日志）、`reporting.py`（LaTeX/Markdown 报告与引用数值扫描）、`validate.py`（运行态 Schema 校验）。
- **`oulad-sem/src/tma/`（8 个 TMA 专用内核）**：`anchor.py`、`core.py`、`daily.py`、`effects.py`、`exploration.py`、`modeling.py`、`pairing.py`、`stats.py`。
- **侧车探索与复核脚本（`oulad-sem/scripts/`）**：
  - 深度探索：`explore_tma_deep.py`、`explore_tma_delay.py`、`explore_tma_followups.py`、`explore_tma_incremental.py`、`explore_tma_patterns.py`
  - 预注册/复核校验：`verify_frozen_increment.py`、`verify_delay_profiles.py`、`verify_restored_parity.py`、`verify_sequence_models.py`、`verify_subgroup_mde.py`、`verify_transfer_summary.py`
  - 中文报告编译：`build_report_zh.py` -> 生成 `oulad-sem/Report_zh.pdf`

---

## 5. 引擎二：`oulad_analysis/` 与 `research/` 研究模块

- **TMA 双周核心与消融**：`assessment_node.py` → `tma_two_week.py` → `tma_click_clusters.py`、`tma_relative_gap_model.py`、`tma_submission_timing.py`、`tma_submission_persistence.py`、`tma_predeadline_burst.py`、`tma_response_attributes.py`。
- **回顾性成绩边界探测**：`tma_score_gap.py`、`tma_score_probe.py`、`tma_score_model.py`（明确标注为非在线回顾上界）。
- **+21/+28 天窗口敏感性与外部方法探针**：`assessment_node_compare.py`、`tma_matched.py`、`wu_method_probe.py`。
- **Day 0–27 历史基线**：`__main__.py`、`features.py`、`matched.py`、`compare.py`、`cluster.py`、`timing.py`、`model.py`（由 `tests/test_pipeline.py` 与 `tests/test_matched.py` 回归守护）。
- **GPU XGBoost 双臂对照**：
  - `research/xgboost_noscore_20261112/`（无成绩 16 特征，与 M2 同 5 折严格对照）
  - `research/xgboost_score_20261111/`（含首次 TMA 成绩，回顾上界对照）

---

## 6. 数据与工程治理边界

1. **原始数据单份存储**：7 张 OULAD CSV 解压并存放于 `data/raw/`（Git 忽略）；`oulad-sem/data/raw/oulad/` 通过相对符号链接指向 `../../../../data/raw/*` 与 `../../../../data/oulad.zip`，两套引擎无缝复用且不产生约 500 MB 的重复拷贝。
2. **行级隔离**：所有包含 `id_student` 的中间 Parquet、配对明细与逐人预测均写入被忽略的 `outputs/` 与 `oulad-sem/data/{interim,processed}/`；版本库仅保留汇总表与图表。
3. **配置冻结**：修改 `oulad-sem/config/config.yaml` 必须同步记录 `oulad-sem/CHANGE_REQUEST.md`、更新 `config.sha256` 并使用新的 `run_id`。
4. **方法学解释边界**：Fail AP 并非准确率；1:1 配对不能推断总体不及格率；首次 TMA 成绩不可作为在线特征宣称；除预注册检查（V1）外，多轮测试集上的增量均属探索性发现。

---

## 7. 仓库清理记录（`chore/clean-twoline`）

本次整理将本地陈旧的 Day 0–27 根目录与多代散落备份统一升级至最新 `TwoLine` (`956a254`) 主干，并完成以下安全瘦身：
- **移除本地冗余目录与重复克隆**：删除 `comparison/`（3 份旧分支完整克隆，曾导致根 `pytest` 39 处收集报错）、27 个旧版 Day 0–27 `runs/`、多版本展板备份（`poster_80x100/`、`backup_before_large_font/`）、重复 ZIP/旧版 PDF、临时 `.run_id_*` 隐藏文件及过时交接说明。
- **移除 `TwoLine` 仓库内验证为零引用的死代码与过期产物（73 个文件）**：
  - 6 个旧版 Day 0–27 孤立模块：`oulad-sem/src/{features,matching,clustering,survival,robustness,windows}.py`
  - 2 个临时原始数据查看脚本：`oulad-sem/scripts/inspect_raw{,2}.py`
  - 1 个过时四周 Slurm 脚本：`jobs/oulad_cpu.slurm`
  - 运行态指针与旧构建产物：`oulad-sem/.last_{full,sim}_run`、`oulad-sem/FIX_REPORT*.md`、`oulad-sem/Group_09_Project.zip`、`oulad-sem/Poster.pdf` 及误提交的 58 个旧版 `oulad-sem/runs/run-20261104T045841Z-4f3088/` 文件。
- **归档与目录规范化**：保留最终展板于 `poster/`、汇报与答辩资料于 `presentation/`、课程原件与中文报告/架构图于 `docs/`，并通过根目录 `Makefile` 统一管理测试与复现流程。
