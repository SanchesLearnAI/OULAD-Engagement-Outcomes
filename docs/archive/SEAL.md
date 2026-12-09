# TMA 合并与框架替换封存记录

- 封存时间：2026-11-08（最后更新 18:20 UTC+8）
- 仓库：https://github.com/SanchesLearnAI/OULAD-Engagement-Outcomes.git
- 工作克隆：`/tmp/merge_work/repo`（用户工作区只写入了本目录与 `comparison/MERGE_PLAN.md`）
- 依据：`comparison/MERGE_PLAN.md`（v3）

## 分支与提交

| 分支 | HEAD | 说明 |
|---|---|---|
| `integration/tma-oliver` | `4dae3e3` | 第一段：从 `origin/TMABefore/After2Weeks`（`01eb3f8`）合入修复后的 `origin/oliver`（`e7cd98d`），加 CI，复现 TMA 基准 |
| `feat/oulad-sem-tma` | `cb31d48` | 第二、三段：把 `oulad-sem/` 的研究内容替换为 TMA 两周设计，重跑、重打包，并补 C1–C4 探索 |

相对 `origin/TMABefore/After2Weeks` 共约 290 个文件、+22,400 / −262。两条分支都只在本地（见"推送状态"）。

### 第一段提交

| 提交 | 内容 |
|---|---|
| `5931ca9` | A1：合入修复版 oliver（0 冲突，全部变更在 `oulad-sem/`） |
| `60d69af` | A2：根 `.gitignore` 的 `outputs/` 不再吞掉 `oulad-sem/outputs/` |
| `7c7d6cc` | A4：CI 增加 `oulad-sem` 的 pytest job |
| `4dae3e3` | A7：README 改为整个仓库的入口，定位改为 TMA 主问题 |

A3（环境与数据）、A5（基准复现）、A6（流水线回归）是验证步骤，没有代码变更。

### 第二段提交

| 提交 | 内容 |
|---|---|
| `739cf8c` | B0：`research/TMA_PRIMARY_PROTOCOL.md` 冻结协议（先于任何新运行） |
| `f6d10e6` | B1：第 0–27 天流水线产物存档为历史基线 |
| `d1092ca` | B2：冻结配置改为 TMA 两周设计，重算 SHA-256，追加变更申请 |
| `63c2510` | B3：`src/tma/`（anchor、daily、pairing、effects、modeling、core） |
| `b40383c` | B4：S02–S12 全部替换为 TMA 分析 |
| `4da5e8e` | B5：测试从 13 个扩到 29 个 |
| `b0a2a67` | B6：模型与已发表阶梯对齐、报告修正、分数与严格特征分离 |
| `31f0840` | B8：全量产物重新生成 |
| `a4a929b` | B7：README 指向冻结协议与交付流水线 |
| `075f43e` | B8b：阶梯图改用分组折的离散度，修正"五次种子"措辞 |

### 第三段提交（C1–C4 探索）

| 提交 | 内容 |
|---|---|
| `b426918` | C1–C4：`src/tma/exploration.py`，S11 增加五处探索步骤，S12 增加附录，配置加 `exploration:` 开关，测试扩到 36 个 |
| `cb31d48` | C5：用新配置重跑并重新打包 |

## 验收

### A4 测试

- 根目录 `python -m unittest discover -s tests`：**28 passed**
- `oulad-sem/` `make test`：**36 passed**（B5 的 29 个 + C1–C4 的 7 个）

### A5 基准复现（合并后、替换前）

用 `oulad_analysis` 原脚本在同一克隆上重跑，与 `results/` 中已提交的表比较。

| 项 | 期望 | 实际 | 通过 |
|---|---|---|---|
| 二分类记录 / Fail | 19,806 / 6,092 | 19,806 / 6,092 | 是 |
| 5% 配对数 / Fail 覆盖率 | 4,768 / 0.7827 | 4,768 / 0.7827 | 是 |
| `post_active_days` / `post_longest_inactive_run` / `post_week2_share` 差 | −0.368 / +0.389 / −0.0368 | 逐值相同 | 是 |
| `submitted_by_cutoff` / `submitted_after_due` 差 | −0.1235 / +0.0839 | 逐值相同 | 是 |
| M0 / M1 五次平均 AP | 0.666262 / 0.668890 | 相同 | 是 |
| `M1_add_submission_distance` AP | 0.671415 | 0.671415 | 是 |
| `S0_additive_score` / 单交互 AP | 0.706335 / 0.713642 | 相同 | 是 |

全表比对（`compare_csv.py`）：
- `tma_two_week` 的 `balance`、`effects`、`daily_profile`、`presentations`、簇表逐值相同；`models.csv` 中 RF 两行差 0.0001–0.0002（并行随机种子），`ap_intervals` 差 3e-4。
- `tma_click_clusters`、`tma_submission_persistence` 最大差 2e-9；`tma_submission_timing` 最大差 3.8e-11。
- `assessment_node` 的 `B1/B3` 有 1e-3 量级差异，原因是 sklearn 版本不同导致 LR 收敛路径不同；`B0/B2` 逐值相同，基准记录、配对数与覆盖率不受影响。

偏差说明：主体验证在 Python 3.14 上完成（3.11 venv 首次 `pip install` 曾卡在 `pyarrow` 下载）。随后补做了 3.11 验证：

- 3.11 venv（pandas 3.1.1 / numpy 2.4.6 / scikit-learn 1.9.1 / duckdb 2.0.0，与 `requirements-lock.txt` 一致）下
  根目录 `unittest` **28 passed**、`oulad-sem` `pytest` **36 passed**。
- `assessment_node` 在 3.11 下重跑两次逐值相同，且与 3.14 的输出**逐值相同**，说明此前记录的
  `node_models.csv` 1e-3 差异来自早期一次的运行环境，不是版本差异。
- 3.11 下 `make sim` 0 errors / 0 warnings（`sim-20261108T102400Z-859c15`，402 events）。

### A6 合并后流水线回归（原第 0–27 天设计）

`sim-20261108T083219Z-9f369f`：516 events，0 errors / 0 warnings，S00–S12 全 ok。

### B6 替换后一致性

| 项 | 期望（A5 实际） | 流水线实际 | 通过 |
|---|---|---|---|
| S02 二分类记录 / Fail | 19,806 / 6,092 | 19,806 / 6,092 | 是 |
| S06 5% 配对数 / 覆盖率 | 4,768 / 0.7827 | 4,768 / 0.7827 | 是 |
| 6 项主要指标差值 | 见 A5 | 逐项相同（< 1e-6） | 是 |
| M0/M1/M2 80-20 五种子 AP（`t08_parity.csv`） | 0.666262 / 0.668890 / 0.671415 | 完全相同 | 是 |
| 随机标签 AP vs Fail 占比 | 差 ≤ 0.02 | 0.3088 vs 0.3069（差 0.0019） | 是 |

主切分（60/20/20）的 M0/M1/M2 是 0.6544 / 0.6574 / 0.6611。它比 80-20 复现值低约 0.01，因为测试记录不同，不是代码差异；同一切分下的复现值完全一致。

### 全量运行

- `sim-20261108T101438Z-fff257`：402 events，0 errors / 0 warnings；S07/S08 为 warn（500 条记录不足以聚类、随机标签区间偏宽）。
- `run-20261108T101537Z-28e708`：417 events，**0 errors / 0 warnings**，S00–S12 全 ok。
- 报告：正文 **7 页**，总 **10 页**；海报 A0 一页。
- 配置 SHA-256：`6772d0022b7e1d6fecd07ed46d7f0b461f770980135861ffbec6c3295e0e7926`

主结果（`t06_primary_holm.csv`，5% 配对 4,768 对）：

| 指标 | Fail − Pass | Holm p |
|---|---:|---:|
| `submitted_by_cutoff` | −0.1235 | 0.006 |
| `submitted_after_due` | +0.0839 | 0.006 |
| `relative_submission_day`（3,859 对） | +1.3809 天 | 0.006 |
| `post_active_days` | −0.3683 | 0.006 |
| `post_longest_inactive_run` | +0.3888 | 0.006 |
| `post_week2_share` | −0.0368 | 0.006 |

### C1–C4 探索结果

| 块 | 结论 | 表 |
|---|---|---|
| C1 入学前背景平衡 | 配对后教育程度 SMD −0.360、IMD +0.161、先前尝试 0.195 仍超 0.10；只保留教育+IMD 完全一致的配对只剩 155 对（3.3%），在该子集 `post_active_days` 差 −0.148、区间跨零 | `t11_x_background_*.csv` |
| C2 重新配对不确定性 | 每次重抽样后重新配对：`post_active_days` 观测 −0.368，重配对区间 [−0.455, −0.347]；`post_longest_inactive_run` 观测 +0.389，区间 [0.353, 0.476]。方向与量级都保持 | `t11_x_rematching*.csv` |
| C2 展示批次异质性 | 19 个批次的随机效应汇总：`post_active_days` 合并 −0.396 [−0.489, −0.304]，$I^2$ ≈ 99.6%；`post_longest_inactive_run` +0.387，$I^2$ ≈ 99.5%。方向一致，量级因批次而异 | `t11_x_heterogeneity.csv` |
| C3 截止日未提交者 | 2,966 条记录在 `d+14` 前未提交：50.8% 最终 Fail、33.1% 退课、16.1% 通过。未提交更像"离开"的证据而不是"失败"的证据 | `t11_x_non_submitter_outcomes.csv` |
| C4 含退课的预警风险集 | 风险集 24,125 条，Fail-or-Withdrawn 占 43.8%；M2 的 AP 0.755、ROC-AUC 0.768。与二分类不可比较 | `t11_x_at_risk_warning.csv` |

C5（HPC）未做：本机全量运行约 1 分钟，远低于计划里的 1 小时触发条件。

### 干净环境复现

`/tmp/merge_work/cleanroom3`，解压 ZIP 后只按包内 README 放置数据（未联网下载），新建 venv：

- `pytest`：36 passed
- `make sim`：退出码 0
- `validate_run.py`：`sim-20261108T101745Z-a47aa5`，402 events，0 errors / 0 warnings

ZIP 含 `src/tma/`、`docs/contracts/`、`Report.pdf`、71 个表、26 个图、`STATUS.final.json`、`run.jsonl`；不含原始数据和 `Poster.pdf`。

## 产物

| 文件 | 大小 | SHA-256 |
|---|---|---|
| `Group_09_Project.zip` | 1,789,505 bytes（184 条目） | `f7ad6cbf8cf070d3e49b7aed1433a7647175b405425f48f83c46e59ea1775520` |
| `Poster.pdf` | 22,453 bytes（A0，1 页） | `600969cc6c05dba8cea401ac1eb1d019486d7d5250aceb529fe6e31376d04392` |

## 推送状态

两条分支都**没有推送**，远端仍只有 `main`、`oliver`、`TMABefore/After2Weeks`。按你的选择，本次只交付本地产物。

如果要推送，需要先补 `workflow` scope（改动涉及 `.github/workflows/test.yml`）：

```bash
gh auth refresh -s workflow
cd /tmp/merge_work/repo
git push -u origin integration/tma-oliver
git push -u origin feat/oulad-sem-tma
```

推送后建议开两个 PR：`integration/tma-oliver` → `main`；`feat/oulad-sem-tma` → `integration/tma-oliver`。

## 未解决事项

1. **CI 未在 GitHub 上真正跑过**。新 job 的依赖清单按本地可用版本写，第一次 Actions 运行需要人工确认。
2. **Python 版本**：已在 3.11 上补做完整验证（28 + 36 测试通过、`assessment_node` 逐值一致、`make sim` 0/0），此前的版本差异疑点已排除；CI 仍未在 GitHub 上实际触发。
3. **S07/S08 在仿真模式下是 warn**：500 条记录不足以稳定聚类，随机标签区间也偏宽；全量运行两项都是 ok。
4. **C1 的结论偏负面**：教育程度与先前尝试次数的不平衡在配对后仍然存在，限制只保留 3.3% 的配对。报告里已按探索性、有限证据写入附录。
5. **C2 的重配对重复次数只有 20 次**（配置 `exploration.rematching_repeats`）。要更稳的区间可以调到 100 次，代价是每次全量多约 10 分钟。
6. 旧模块（`features.py`、`matching.py`、`clustering.py`、`survival.py`、`robustness.py`、`windows.py`）已标注为历史代码，不再被新阶段导入，保留作测试与存档比较。
7. **HPC（C5）未做**，触发条件是本机全量超过 1 小时，目前不满足。


---

# 附加：深度探索与验证（2026-11-08 晚）

主交付之后又做了两轮工作，均在本目录留有副本，主线代码在 `feat/oulad-sem-tma`。

## 深度探索（`exploration/`）

E1–E10 与 A1、A2、B1，共 10 个脚本（`explore_tma_*.py`）与 61 个结果文件。核心发现：

| 发现 | 数值 | 性质 |
|---|---|---|
| Fail 的差异在"离开更久"而非"离开更多" | 最长沉默 +0.389 天，沉默段数 −0.06 | 描述性，四层点击量内方向一致 |
| 配对把点击量差异压平 | 未匹配 −76.96 → 配对 −0.05 | 设计事实 |
| 内容类规律序列更像 Pass | 剔除零点击后 5/35 模式显著 | 描述性，支撑度低 |
| 背景特征是增量小头 | 全部−仅行为 AP +0.028 | 与 Wu et al. 2026 方向一致 |
| 深度指标无预测增益 | ΔAP +0.0009 [−0.0011, +0.0032] | 探索阶段 |
| 预警容量 | Top-5% 精确率 96.4%、召回 15.7% | 可直接用于名额设计 |

## 验证（`verification/`）

V0–V6，分支 `verify/exploration-checkpoints`，已 `--no-ff` 合回主线，标签 `verify-v1`。

| 项 | 结论 |
|---|---|
| V1 冻结增量检验 | ΔAP +0.0013 [−0.00075, +0.00325]，**无增量**，与预注册预期一致 |
| V2 外推汇总 | 折间原始 AP 不可比；按相对 no-skill 提升，最弱是 CCC（+0.282）而非 AAA |
| V3 子群审计 | 性别差校正后显著（+0.051，BH p=0.025）；其余四项小于 MDE，只能写"检不出" |
| V4 延迟剖面 | **否定**文献三分型：剖面主要代理窗口长度，配对内一致率 0.516 < 随机期望 0.542 |
| V5 序列基线 | 日序无信息（打乱后 AP 不变）；有序 MLP 比 M2 差 0.114；补上 M2 特征后仍无增量 |

协议文件：`verification/VERIFICATION_PLAN.md`、`verification/TMA_DEEP_PROTOCOL.md`（后者在首次运行前提交，提交时间即冻结时间）。

## 版本

| 标签 | 提交 | 内容 |
|---|---|---|
| — | `93aca98` | 深度探索完成 |
| `verify-v1` | `9352eda` | 验证完成并合回主线 |

测试：44 passed（原 36 + 验证脚本决策规则的 8 个）。

## 未完成与限制

1. **真正的 GRU / Transformer 未跑**：PyTorch 的 138 MB 轮子在本机链路上反复下载失败，按计划回退到 scikit-learn MLP，结果文件里注明了"不是 RNN"。要做需要换网络环境或用云端。
2. **外部数据集复现（C3）未做**：需要另一份 LMS 日志。
3. **A3 的剖面数敏感性未做**：V4 只在 k=3 下检验，k=2/4 的结论未验证。


---

# 附加二：独立审核与整改（2026-11-08 21:30）

用独立 subagent 对探索与验证两部分做了合并前审核，结论 `merge-with-fixes`，列出 9 个阻塞问题。逐条处理后已合回主干。

## 阻塞问题与处理

| 编号 | 问题 | 处理 |
|---|---|---|
| B1 | `explore_tma_deep.py` 的 `fillna` 左右列数不等（5 vs 6），脚本在任何提交上都无法运行 | 改为单一列名列表，已重跑 |
| B2 | E2「窗口内第二个 TMA 截止日」前提不成立：19 个批次的最小相邻间隔 21 天 > 14 天 | 重写为锚点提交事实，新增 `e2_deadline_spacing.csv` |
| B3 | README 的 E2 结论建立在退化列上 | 随之改写 |
| B4 | `sfi_flag_out_of_range` 实际标记的是「无提交」，不是「越界」 | 拆成两个标志；越界率从 24.8% 修正为 0.10% |
| B5 | `run_structure` 游程标志错位（`longest_active_run` 4.18 → 2.36） | 改为以 `row[0]` 起始 |
| B6 | E5 子群 p 值由间隔离散度构造，恒等于 1.0，永远不可能显著 | 删除该列，改引 V3 的 bootstrap 区间 |
| B7 | 已提交的 E6 表来自 200 次置换，文档写 1000 次 | 用 1000 次重跑 |
| B8 | 四个 `*_records.parquet` 与 `a2_type_coverage.csv` 含学生级数据 | 取消跟踪，加入 `.gitignore` |
| B9 | 性别差 p 值恰在 400 次 bootstrap 的下限 | 标注「在分辨率内显著」 |

## 额外修正（审核列为非阻塞，但影响结论）

- **MDE 公式不是 Hanley–McNeil**（原式把相关项置零、分母用 n(n−1)），低估约 13%。改用正确公式后，低于 MDE 的对比从 6 项变为 7 项。
- **V3 的「仅行为」特征集含 `id_assessment` 与课程长度**，后者等价于批次标识。已从行为集排除，整体 AUC 微调为 0.766 / 0.791。
- **E9 的沉默指标与主指标代数等价**：`沉默段数 × 平均沉默 = 14 − 后段活跃天数` 对 100% 记录成立，`最长沉默` 与 `post_longest_inactive_run` 完全相同。已改称「主指标的分解」，不再作为独立发现。
- **V1 的冻结特征集随 E2 返工而变**（9 项 → 8 项，三个退化列换成两个锚点列），协议补了修订记录，并增加去重补充臂。修订后结论不变：ΔAP +0.00027 [−0.00039, +0.00095]，无增量。

## 版本

| 提交 | 内容 |
|---|---|
| `762c80c` | 9 个阻塞问题 + 4 项额外修正 |
| `c761727` | 合回 `feat/oulad-sem-tma`（`--no-ff`） |

测试：50 passed（oulad-sem）+ 28 passed（根目录）。

## 审核建议的「不做」

- 不新增阶段。五个探索脚本与五个验证脚本保持为**文档化的旁路分析**，它们读 `data/processed/`（被忽略）并写 `results/`，无法满足 `validate_run.py` 的闸门要求。已在 `HOW_TO_REBUILD.md` 写明重建前提与精确参数。
- 若要把 E7 的配对内符号检验或 B1 的名额曲线提升为正式结论，正确路径是塞进 S11 已有的 `exploration` 配置开关，让它获得 run 日志和校验记录。


---

# 附加三：推送记录（2026-11-09）

推送在用户自己的终端完成，全部使用快进方式，没有强制推送。

| 远端 ref | 提交 | 说明 |
|---|---|---|
| `refs/heads/feat/oulad-sem-tma` | `c761727e48d4e974a2d9b11fa9d39c0445b45acb` | 第二、三段主体：TMA 两周设计替换、深度探索、验证、审核整改，48 个提交领先 `main` |
| `refs/heads/integration/tma-oliver` | `4dae3e36a1d93ef195b0b67ad8769e9295d6b95e` | 第一段合并分支（`feat` 的祖先） |
| `refs/tags/verify-v1` | `9352eda53f24f28b16d564bac67afcf8fb8cbdf4`（附注标签 `e2ba9cac`） | V0–V6 验证完成 |
| `refs/tags/verify-v2` | `c761727e48d4e974a2d9b11fa9d39c0445b45acb`（附注标签 `5634813a`） | 审核整改合回主干 |

相对 `main`：462 个文件，+54,514 / −208。

## 首次尝试失败的原因

前两次 push 报 `Failed to connect to github.com port 443 after 22312 ms`，是网络超时，不是权限问题（权限问题此前已通过补 `workflow` scope 解决）。标签推送恰好成功，一度造成"已推送"的错觉；随后重试分支推送成功。

## 推送后核对

- 远端 `feat/oulad-sem-tma` 上 `.github/workflows/test.yml` 含 `pipeline` 与 `oulad-sem` 两个 job，说明 workflow 变更确实落地。
- 远端 `feat/oulad-sem-tma` 上存在 `research/TMA_PRIMARY_PROTOCOL.md`、`research/TMA_DEEP_PROTOCOL.md`、`oulad-sem/src/tma/stats.py`、`results/tma_deep_exploration_20261108/VERIFICATION.md`。
- `git ls-tree` 中没有 `*records.parquet`、`a2_type_coverage.csv`、`data/raw/`，学生级数据未被推送。

## 尚未做

- **没有开 PR**。仓库现有一个未关闭的 PR #5（oliver → main，2026-11-04 创建）。`feat/oulad-sem-tma` 与 `integration/tma-oliver` 都还没有 PR；建议先合 `integration/tma-oliver`，再让 `feat` 以它为 base，或者直接对 `main` 开一个包含全部的 PR。
- **CI 已在 GitHub 上跑通**：`feat/oulad-sem-tma` 的推送触发 run `42572846020`，两个 job 全部成功——
  `pipeline`（根目录 28 个 unittest，1m36s）与 `oulad-sem`（pytest，27s）。`integration/tma-oliver`
  的推送同样成功（run `42572850754`，1m05s）。只剩两条非阻塞提示：actions 的 Node 20 弃用警告、
  `ubuntu-latest` 将于 2026-10-19 迁移到 Ubuntu 26。
- 远端 `main` 未改动，仍是 `5b533cb`。


---

# 附加三：报告更新与中文版（2026-11-09）

## 改了什么

1. **修正表 8 的说明**：原文写「M4 adds the first-TMA score」，但冻结配置把成绩排除在严格特征之外，表里根本没有 M4 行。改为明确说明 M4 因配置而未列入。
2. **新增附录 B「验证」**：把之前只存在于 `results/` 的验证结论接进报告——预注册增量检验、外推汇总、带 MDE 的子群审计、两个负对照（延迟分型、日序）。数据从 `results/tma_deep_exploration_20261108/` 读取，表缺失时该节自动省略而不是让阶段失败。
3. **中文对照版** `Report_zh.pdf`：由 `oulad-sem/scripts/build_report_zh.py` 从同一批表生成，结构逐节对应，数字由脚本保证一致（抽查 14 个关键值，英文版与中文版出现次数完全吻合）。

## 页数

| 版本 | 总页数 | 正文 |
|---|---:|---|
| 英文（更新后） | 12 | 7 页 |
| 中文对照 | 11 | 6 页 |

中文版少一页是因为 `ctexart` 的段距与字体度量不同；两份都在 6–10 页要求内。

## 提交

| 提交 | 内容 |
|---|---|
| `d516afe` | 附录 B + M4 说明修正 |
| `9c47878` | 中文版与生成脚本 |

测试：50 passed。校验：`validate_run.py` 0 errors / 0 warnings（662 events）。

## 注意

中文版是**对照阅读**用的，不是提交件；如果两份出现不一致，以英文版为准。中文版没有进 `Group_09_Project.zip`，需要单独取用。


---

# 附加三：前窗与相对差距补回（2026-11-11）

## 问题

集成后的分支只保留了 TMA 两周设计的**后段**，原 TMA 分支的前段分析被丢掉了。逐列核对：原分支 34 个工程特征里有 15 个缺失。

| 缺失项 | 说明 |
|---|---|
| `pre_before_due_clicks`、`pre_before_due_active_days`、`log_pre_before_due_clicks` | 截止日之前的聚合量 |
| `pre_last1_share`、`pre_last3_share`、`pre_due_share` | 截止前 1 天、3 天与截止日当天的点击份额 |
| `pre_last1_rate_lift`、`pre_last3_rate_lift` | 速率提升（与原分支同定义） |
| `pre_last1_lift_x_late`、`pre_last3_lift_x_late` | 与逾期提交的交互 |
| `relative_click_gap`、`both_zero_clicks` | 前后相对差距及其零标记 |
| 点击量分层配对 | 原分支 `tma_click_clusters` 的零/低/高簇内配对 |

前窗并非完全没有：`pre_clicks`、`pre_active_days`、`last3_share` 和 S03 的日曲线都在。缺的是**爆发特征**这一族，以及整条相对差距链路。

## 补回内容

| 位置 | 内容 |
|---|---|
| `src/tma/daily.py` | `burst_features()`（截止日当天不计入爆发聚合）、`relative_click_gap()`（双方为零时返回 0）、`both_zero_clicks` |
| `src/tma/exploration.py` | `volume_clusters()`、`within_cluster_pairs()`（跨簇配对丢弃而非重分配）、`cluster_summary()` |
| S04 | 特征字典补 13 个新列 |
| S06 | `t06_effects.csv` 报告前窗与差距指标 |
| S11 | C5 点击量簇内配对、C6 相对差距消融臂（均为 `exploration:` 开关控制的探索块） |
| S12 | 匹配对比节新增前窗表 |

## 验证

| 项 | 结果 |
|---|---|
| 六项主要指标 | 逐值不变：−0.1235 / +0.0839 / +1.3809 / −0.3683 / +0.3888 / −0.0368 |
| 5% 配对数 | 4,768 不变 |
| parity（M0/M1/M2） | 0.666262 / 0.668890 / 0.671415 不变 |
| 相对差距与原分支对比 | Fail −0.319176、Pass/Dist 合成 −0.219912、both_zero 789，**abs_diff = 0.0** |
| 冻结阶梯是否读到新列 | 否（`verify_restored_parity.py` 断言） |
| C5 簇内配对 | zero 607 / low 2,140 / high 2,018，跨簇丢弃 3 对 |
| C6 差距消融 | AP 0.661077 → 0.661145（+0.00007），与"增益接近零"一致 |
| 全量运行 | `run-20261111T064710Z-d4c613`，430 events，0 errors / 0 warnings |
| 仿真运行 | `sim-20261111T064603Z-d72700`，415 events，0 errors / 0 warnings |
| 报告 | 正文 7 页、总 13 页 |
| 测试 | 60 passed（oulad-sem）+ 28 passed（根目录） |

## 配置

新 SHA-256：`2bc4d5928c655f891121cbea2ca9062794f8eff07c54abd6bec1797dbbb8f040`

## 版本与推送

| 提交 | 内容 |
|---|---|
| `2c18d8c` | 补回前窗爆发特征、相对差距、点击量簇内配对 |
| `4f8cb51` | 用新 run 重新生成交付物 |

分支 `feat/restore-pre-window-and-gap` 已推送到远端（`4f8cb51`），可开 PR 合入 `feat/oulad-sem-tma` 或 `main`。

## 已知摩擦点

`oulad-sem/` 的根 `STATUS.json` 与 `Group_09_Project.zip` 是单例：先跑仿真再跑全量，仿真那次 S12 的 ZIP 哈希校验会对不上。要两次都干净，必须按"先 sim、后 full"的顺序执行。

## 产物

| 文件 | 大小 | SHA-256 |
|---|---|---|
| `Group_09_Project.zip` | 1,857,623 bytes（205 条目） | `f78ae7817283a770d9a894b2bed41dd9aca342deef3fe65e848cf89a540ee7a7` |
| `Report.pdf` | 195,139 bytes | `8ce6eb84f7fbe2f762e5533ec7547170d93fb5d7eb21a90151ce16b87312671d` |
| `Poster.pdf` | 22,451 bytes | `80f492d5c2d95dd96adb1e3e58b2de3c607d62eef46d499c63c5e4d71f5afe6e` |


---

# 附加四：附录补全（2026-11-11 15:20）

## 问题

附录开头写"Four exploratory blocks"，实际已有六块；更重要的是，**TMA 分支最核心的模式分析在报告里完全缺席**。核对：正文 1–7 页 `cluster` 出现 0 次，附录只有 Table 15 一张时序聚类表，而 E7/E6/A2 的日模式与类型序列检验一张表都没有。

## 改动

| 位置 | 内容 |
|---|---|
| 附录 A | 补 C5（点击量零/低/高簇的总体、簇内平衡、簇内效应三张表）与 C6（相对差距消融臂）；块数从"Four"改为"Six" |
| 附录 B（新增） | E7 日模式配对符号检验、A2 活动类型序列、A1 按点击量四分位的沉默差 |
| 读取修正 | `pattern` 列按文本读入，否则 `000`/`00`/`0` 会塌成同一个值 |

## 附录 B 的三条结论

1. **E7**：24/36 个日模式在配对内显著。Fail 侧偏向连续沉默（`000` 优势比 1.44、`00` 1.40），Pass 侧偏向混合活跃（`122` 0.65、`112` 0.73）。报告明确写"沉默段和活跃段是同一条活跃天数差异的两种描述"。
2. **A2**：剔除零点击后 10/35 个类型序列显著，且**全部偏向 Pass**——不存在 Fail 特有的活动顺序，只有 Fail 缺少规律的内容类活动。同时标注这条不构成预测增量。
3. **A1**：最长沉默差在四个点击量四分位内全部为正（+0.151 / +0.560 / +0.394 / +0.462），最弱的是最低层。这正好反驳"是重度点击者伪影"的质疑。

## 验证

- 正文仍 7 页；总页数 13 → 15；表格 25 → 32 张
- 全量 run `run-20261111T064710Z-d4c613`：662 events，0 errors / 0 warnings
- 测试 60 passed
- 主要指标、配对数、parity 表全部未变

## 版本

| 提交 | 内容 |
|---|---|
| `764418b` | 附录补 C5/C6 + 新增附录 B；已推送远端 |

## 产物

| 文件 | 大小 | SHA-256 |
|---|---|---|
| `Report.pdf` | 205,621 bytes（15 页） | `051a0096459818215c1cdd761ed394f006582bbf3303ac0815b6bb4af089b4aa` |
| `Group_09_Project.zip` | 1,880,030 bytes（207 条目） | `04f1f34d8906776379c533963914152fb0a332430c9848e520f301428771df71` |
| `Poster.pdf` | 22,451 bytes | `80ddeba856cbc6f119f2e50d994d24c086446b6dcca23bab05b959919719abb6` |
