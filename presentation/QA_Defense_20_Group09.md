# Group 09 · AIAA 3111 On-Site 20-Question Q&A Defense Bank（中英双语对照版）

> [!IMPORTANT]
> **考官现场规则解读（来自官方 Rubric 第 1–2 页）**
> - **总节奏**：`3 分钟路演` + **`2 分钟 Q&A`（占现场总分 `30 / 50 分`！）**。
> - **考官提问套路（Fast Strategy）**：考官在 `2 分钟` 内只会挑 **`2 道核心预设题 + 最多 1 道任务追问`**（如果在 3 分钟路演里已经把方法讲得很清楚，考官会跳过 `Q1A`，直接问 **`Q2A + Q3A`** 或 **`Q1B + Q3A`**）。
> - **拿满 `9–10 分 (Excellent)` 的三大铁律**：
>   1. **手必须立刻指上海报的具体图/表/数字**（切忌空口说“效果更好”）；
>   2. **每题控制在 `25–30 秒`（约 `40–55` 个英文词）**，让考官来得及问完第 2–3 题；
>   3. **严守因果边界**（绝不能把观察性关联说成因果，局限性必须具体，不能只说“数据不够”）。

---

## 模块一 · Project Understanding（项目理解 · 10 分）
*官方 `9–10 分` 锚点：把模型与预处理选择直接绑定到数据特性上，并清晰说明权衡（trade-offs）。*

### Q1 · `[官方必考预设 Q1A]` 为什么选紧凑汇总特征 + LR/XGBoost，而不是更简单基线或深度序列模型？最关键的预处理是什么？
- **Judge Prompt**: *"Why did you choose this model and feature representation over simpler baselines or deep models? What preprocessing step mattered most?"*
  - **考官提问中文**：为什么选择这个模型与特征表示，而不是更简单的基线或深度模型？数据预处理里最关键的一步是什么？
- **手指位置**：`Fig. 1` → `B1` → `B4 底部小字` → `Table 3`
- **25s 英文满分回答**：
  > "Different OULAD courses run on different schedules, so our **most critical preprocessing step** in **Figure 1** was anchoring **Day 0** at the **first weighted TMA deadline** and strictly masking all events after **Day +14**. For representation, our **16 compact spacing-and-submission summaries** beat click-total baselines (`0.613 → 0.670 AP` in **B1**) and even outperformed a daily-click neural network (`0.661 vs 0.547 AP` in **B4**), while keeping student profiles interpretable for tutors in **Table 3**."
- **英文回答中文对照**：
  > “不同 OULAD 课程的开课节奏不同，因此我们在 **Fig. 1** 中**最关键的预处理**，是把**第 0 天**锚定在**首次计分 TMA 截止日**，并严格遮蔽 **Day +14** 之后的所有记录。在特征表示上，我们提取的 **16 维紧凑学习节奏与提交汇总特征**不仅击败了纯点击量基线（**B1** 中 AP 从 `0.613` 升至 `0.670`），还优于日点击序列神经网络（**B4** 中 `0.661` 对比 `0.547 AP`），同时在 **Table 3** 中保留了助教能直接看懂的学生画像。”
- **拿分点**：预处理绑定“不同课程日历节奏不同 + 防跨期泄漏”；同时对比更简单基线（`0.613`）和更复杂基线（MLP `0.547`），给出“准度 + 可解释性”双赢权衡。

---

### Q2 · `[官方必考预设 Q1B]` 你们在 OULAD 数据集上踩过的最具体的一个“数据坑”是什么？怎么解决的？
- **Judge Prompt**: *"Walk me through one specific data challenge you hit — missingness, imbalance, noise, or leakage — and how you fixed it."*
  - **考官提问中文**：请具体讲一个你们在这个数据集上遇到的坑（如缺失、不平衡、噪声或数据泄漏），以及你们是怎么修复的？
- **手指位置**：`Fig. 1` → `Fig. 3`
- **25s 英文满分回答**：
  > "Our biggest trap was **late-submission timestamp leakage**. OULAD stores one final submission date — so if a student handed in work on **Day +16**, using that raw column leaks future behaviour into **Day +14**. We fixed this with strict **as-of Day +14 masking**, treating post-window submissions as **missing**, and verified zero leakage with a **label-permutation test**, where AP immediately dropped back to the **30.8% base rate**. We also removed module **GGG** because its TMAs carry **zero grade weight**."
- **英文回答中文对照**：
  > “我们遇到的最大陷阱是**迟交作业的时间戳泄漏**。OULAD 只保存一个最终提交日期——如果学生在 **Day +16** 才交作业，直接用原始字段就会把未来信息泄漏到 **Day +14**。我们通过严格的 **Day +14 时点遮蔽**修复了这个问题，把窗口后的提交一律记为**未交（missing）**，并用**标签置换检验**验证零泄漏——打乱标签后 AP 立刻跌回 **30.8% 的随机基线**。此外，我们也剔除了 **GGG** 课程，因为它的 TMA **成绩权重为 0%**。”
- **拿分点**：真实工程细节（`Day +16` 补交泄漏 + 置换检验跌回 `0.308` + 剔除 `0%` 权重 `GGG`），直接证明工作真实性。

---

### Q3 · `[官方分类任务追问]` 怎么划分训练/测试集防泄漏？为什么选 Average Precision (AP) 而不是 Accuracy？
- **Judge Prompt**: *"How did you split train and test to prevent data leakage, and why choose Average Precision instead of Accuracy?"*
  - **考官提问中文**：你们是如何划分训练集和测试集来防止数据泄漏的？为什么选择 Average Precision（AP）而不是准确率（Accuracy）？
- **手指位置**：`Top KPI 1 & 4` → `Methods · B` → `Fig. 8`
- **25s 英文满分回答**：
  > "First, because students can enrol in multiple modules, all **80/20 splits** and holdouts were **grouped by student ID** so the same person never appeared in both train and test; we also tested **2013-to-2014** and **leave-one-course-out** splits. Second, since only **30.8%** fail, predicting everyone passes already gives **69.2% accuracy** while catching zero failures. **Average Precision** directly measures **failure concentration near the top of the risk list** across tutor outreach budgets, without fixing an arbitrary `0.5` threshold."
- **英文回答中文对照**：
  > “首先，由于同一名学生可能选修多门课程，我们所有的 **80/20 划分**与留出集都**按学生 ID 分组隔离**，确保同一个人绝不同时出现在训练集和测试集；我们还做了 **2013 到 2014 跨年划分**与**留一课程（LOMO）划分**。其次，因为挂科率只有 **30.8%**，全猜通过也能拿到 **69.2% 的准确率**却一个挂科生都抓不到。**Average Precision（AP）** 则不依赖固定的 `0.5` 阈值，能直接衡量不同助教联系预算下**高风险名单头部的挂科集中度**。”
- **拿分点**：精准命中官方 Part 2 Classification 两连问（`id_student` 分组防跨课重修泄漏 + 类别不平衡下 Accuracy 虚高 `69.2%`）。

---

### Q4 · 为什么观察窗口选“首次计分 TMA 前后各 14 天（共 28 天）”，而不是直接取开学前 4 周？
- **Judge Prompt**: *"Why anchor your 28-day window around the first TMA deadline (`Fig. 1`) rather than calendar weeks 1 to 4?"*
  - **考官提问中文**：为什么把 28 天观察窗口锚定在第一次 TMA 截止日（`Fig. 1`），而不是直接取开学第 1 到第 4 周？
- **手指位置**：`Top KPI 2` → `Fig. 1` → `Fig. 2`
- **25s 英文满分回答**：
  > "Across the **19 offerings**, the first graded TMA falls on different calendar days. Taking raw days 0 to 27 would mix pre-deadline cramming in one course with post-deadline recovery in another. Anchoring **Day 0** at the first graded TMA aligns every cohort around the **exact same behavioural shock** seen in **Figure 2**, while still staying inside the **first 15%** of a typical course — early enough for tutors to intervene."
- **英文回答中文对照**：
  > “在 **19 个课程批次**中，第一次计分 TMA 的日历天数各不相同。如果机械取开学第 0 到 27 天，就会把一门课的考前突击和另一门课的考后恢复混为一谈。把 **Day 0** 锚定在首次计分 TMA 截止日，能把所有班级对齐到 **Fig. 2** 所示的**同一个行为冲击节点**上，同时整个窗口仍处于课程前 **15%** 的早期阶段，完全来得及让助教介入。”
- **拿分点**：指着 `Fig. 2` 截止日尖峰，说明对齐教学里程碑才能消除跨课程日历错位。

---

### Q5 · `Fig. 3` 里有 `4,319` 名退课（Withdrawn）学生，为什么主样本只留 `19,806` 名 Pass/Fail？剔除退课生会有偏差吗？
- **Judge Prompt**: *"In `Fig. 3`, `4,319` students later withdrew. Why exclude them from your `19,806` main sample, and does that bias your model?"*
  - **考官提问中文**：在 `Fig. 3` 中有 `4,319` 名学生后来退课了，为什么你们在 `19,806` 人的主样本中排除了他们？这会不会造成模型偏差？
- **手指位置**：`Fig. 3` → `Fig. 2 (橙色虚线)`
- **25s 英文满分回答**：
  > "First, anyone who dropped out **before Day +14** had already left and isn't an outreach target. Among the **24,125** still registered on Day +14, administrative withdrawal often reflects external work or health shocks rather than exam failure, so keeping **19,806 pass/fail** records gives a clean academic endpoint. Still, we ran a separate sensitivity test **including post-window withdrawals** as positive risk across all **24,125** students, and our model reached an even higher **0.755 AP**."
- **英文回答中文对照**：
  > “首先，在 **Day +14 之前**就已经退课的人早已离开课程，并不是助教预警的目标。在 Day +14 仍然在读的 **24,125** 名学生中，后续行政退课往往源于外部工作或健康突发原因，而非单纯学业挂科，因此保留 **19,806 条通过/挂科**记录能得到更干净的学业结局。同时，我们也专门做了一项敏感性检验：把窗口后的退课生也作为正类风险纳入全部 **24,125** 人测试，模型取得了更高的 **0.755 AP**。”
- **拿分点**：既解释了删去窗口前退课防截断偏倚，又给出 `24,125` 全风险集 `AP = 0.755` 的实证兜底。

---

### Q6 · 为什么你们的线上主模型不用第一次 TMA 分数（`Without marks`），而把含分数模型标为 `retrospective`？
- **Judge Prompt**: *"OULAD contains TMA1 marks — why did you make the mark-free model (`0.679 AP`) your primary model instead of the `0.720 AP` model with marks?"*
  - **考官提问中文**：OULAD 数据集明明有第一次 TMA 成绩，为什么你们把无分数模型（`0.679 AP`）作为主模型，而不是带分数的 `0.720 AP` 模型？
- **手指位置**：`B2 · Table 2` → `B3 · Fig. 7` → `B4 · Fig. 8`
- **25s 英文满分回答**：
  > "Because OULAD logs **when students submit**, but **never logs when tutors finish grading and release marks**. On **Day +14**, submission timestamps are guaranteed to be available in real time, whereas marks might take another week or two. That's why **Figures 7 and 8** use our **real-time mark-free model** (`0.679 AP`), while **Table 2** reports the **with-marks model** (`0.720 AP`) strictly as a retrospective benchmark."
- **英文回答中文对照**：
  > “因为 OULAD 记录了**学生何时提交作业**，但**从未记录助教何时批改完并公布分数**。在 **Day +14** 当天，作业提交时间戳一定实时可得，而分数可能还要再过一两周才出来。因此 **Fig. 7 和 Fig. 8** 使用的是**可实时部署的无分数主模型（`0.679 AP`）**，而 **Table 2** 里的**带分数模型（`0.720 AP`）**仅作为事后回顾上限参照。”
- **拿分点**：把数据字段局限（缺少发分时间戳）转化为严谨的工程部署逻辑。

---

## 模块二 · Answers & Evidence（证据与消融防守 · 10 分）
*官方 `9–10 分` 锚点：直接指向海报上的具体数字、图表、划分方式和消融实验证明结论可靠。*

### Q7 · `[官方必考预设 Q2A]` 指着海报上一张图或表说说：怎么证明你们的提升不是随机噪声或不公平对比？
- **Judge Prompt**: *"Point to one figure or table on your poster — how do you know the gain isn't random noise or an unfair comparison?"*
  - **考官提问中文**：指着海报上某张图或表说说：你们怎么证明这些提升不是偶然波动或是不公平的对比？
- **手指位置**：先指 `Fig. 6`（行为线），再指 `Table 2` & `Fig. 7`（预测线）
- **30s 英文满分回答**：
  > "We can show this on **both sides**. In **Figure 6**, after matching pairs within `5%` of clicks inside the **same offering**, failing students had fewer active days and longer gaps in **all 19 out of 19 offerings** — with **95% bootstrap intervals** in **Figure 5** excluding zero (`−0.37 days, [−0.44, −0.30]`). On the modeling side in **Table 2**, logistic regression and XGBoost were evaluated on the **exact same five student-grouped splits**: XGBoost won **5 out of 5 splits**, and in **Figure 7** our mark-free model beat baseline in **all 6 unseen courses**."
- **英文回答中文对照**：
  > “我们可以从**两条线**同时证明。在 **Fig. 6** 中，我们在**同班级内**按点击量 `5%` 误差配对后，挂科生在**全部 19 个班级里的每 1 个班级**都表现出更少活跃天数与更长断联空档——**Fig. 5** 的 **95% Bootstrap 置信区间**也完全不含零（`−0.37 天, [−0.44, −0.30]`）。在建模侧的 **Table 2** 中，逻辑回归与 XGBoost 在**完全相同的 5 次学生隔离划分**上对比，XGBoost **5 次全胜**；且在 **Fig. 7** 中无分数模型在**全部 6 门未见课程**上都显著超过基线。”
- **拿分点**：`19/19` 班级同号 + `95% Bootstrap CI` + 同切分 `5/5` 全胜 + `6/6` 跨课程验证。

---

### Q8 · `[官方必考预设 Q2B]` 在得到最终结果前，哪个消融或对比实验最出乎意料，或者失败了？
- **Judge Prompt**: *"Which baseline or ablation result surprised you most, or failed before you reached your final result?"*
  - **考官提问中文**：哪个消融或对比实验最出乎意料，或者在得出最终结果前你们踩过什么失败实验？
- **手指位置**：`B4 底部文字` → `A3 · Table 1 最后一行`
- **30s 英文满分回答**：
  > "**Two results** really surprised us. First, at the bottom of **B4**, we trained a **neural network on raw 14-day daily click sequences**, expecting sequence order to win — yet it only got **0.547 AP** versus **0.661** for compact summaries, and adding **20 fine-grained VLE resource types** gave **zero gain** (`−0.0003 AP`). Second, in **Table 1**, once we matched on **both prior clicks and TMA marks**, our sample shrank to **410 pairs** and behavioural intervals crossed zero — showing study rhythm is real, but secondary to assignment completion."
- **英文回答中文对照**：
  > “**有两个结果**最出乎我们意料。第一，在 **B4 底部**，我们原本以为用 **14 天原始日点击序列训练的神经网络**会凭时序胜出，结果它只拿到 **0.547 AP**，远低于紧凑汇总特征的 **0.661**；而且加上 **20 维细分 VLE 资源类型**也没有带来任何增益（`−0.0003 AP`）。第二，在 **Table 1** 中，一旦同时按**前段点击和 TMA 分数**严控配对，样本缩水到 **410 对**且行为指标置信区间跨零——说明学习节奏差异确实存在，但次于作业完成情况。”
- **拿分点**：坦诚报出深度序列模型（`0.547`）、20 维资源细分零增益和 410 对严控边界。

---

### Q9 · `Table 2` 里 XGBoost 只比逻辑回归高了 `+0.0073 AP`（`0.6714 → 0.6788`），这么小的提升有必要上树模型吗？
- **Judge Prompt**: *"In `Table 2`, `+0.0073 AP` is less than 1 percentage point. Why is XGBoost's margin so small, and does it actually matter?"*
  - **考官提问中文**：在 `Table 2` 中，`+0.0073 AP` 不到 1 个百分点。为什么 XGBoost 的领先幅度这么小？这真的有意义吗？
- **手指位置**：`B1` → `B2 · Table 2` → `Table 3 (Row C)`
- **25s 英文满分回答**：
  > "The margin is small **because feature engineering in B1 already did the heavy lifting**, lifting linear AP from **0.613 to 0.670**. What XGBoost adds (`+0.0073`, positive in **all 5 splits**, plus lower Brier error `0.1593`) is **non-linear interaction discovery** — like **Profile C in Table 3**, catching students who submitted on time yet went silent for seven days, and inspiring the **missing-work gap term** that recovered `+0.0073 AP` inside linear regression too."
- **英文回答中文对照**：
  > “差距之所以小，是因为 **B1 中的特征工程已经扛下了主要提升**，把线性模型的 AP 从 **0.613 拉到了 0.670**。而 XGBoost 额外贡献的 `+0.0073`（在**全部 5 次划分上稳定为正**，且 Brier 误差更低 `0.1593`）在于**发现非线性交互结构**——比如 **Table 3 的画像 C**，能抓出按时交作业后却突然消失 7 天的学生；同时它也启发我们在逻辑回归里加入了**未交作业×空档交互项**，同样追回了 `+0.0073 AP`。”
- **拿分点**：说明“好特征让线性模型逼近上限 + XGBoost 帮助发现高阶交互项”。

---

### Q10 · 详细讲讲 `Methods · A` 和 `Fig. 4` 的 1:1 配对细节：为什么卡 `5%`？为什么零点击单独配？没配上的 `21.7%` 挂科生去哪了？
- **Judge Prompt**: *"How exactly did your 1:1 matching in `Fig. 4` work? Why `5%`, why match zeros exactly, and what about the `21.7%` unmatched failures?"*
  - **考官提问中文**：`Fig. 4` 里的 1:1 配对具体是怎么做的？为什么卡 `5%` 阈值？为什么零点击必须精确配零点击？没配上的 `21.7%` 挂科生去哪了？
- **手指位置**：`Methods · A` → `Fig. 4`
- **25s 英文满分回答**：
  > "Within each course offering, we paired each failed record to the closest passed record **without replacement**, requiring post-deadline clicks within **5%** (`73.11 vs 73.16` mean clicks). **Zero-click** students had to match **zero-to-zero** (`607 pairs`), since zero clicks automatically fix active days at zero. That matched **4,768 pairs — 78.3% of all failures**. The unmatched **21.7%** were mostly very-low-click failures where passing peers were scarce, making our matched contrast **conservative**."
- **英文回答中文对照**：
  > “在每个课程批次内部，我们对每名挂科生进行**无放回的最近邻配对**，要求截止后 14 天的总点击量误差在 **5% 以内**（均值配平到 `73.11` 对 `73.16` 次）。**零点击学生必须零对零精确配对**（共 `607` 对），因为零点击直接决定了活跃天数为零。最终共配成 **4,768 对——覆盖全部挂科生的 78.3%**。未配上的 **21.7%** 主要是极低点击的挂科生，同班里找不到同等低点击的通过同学，这也使我们的配对对比估计**更加保守**。”
- **拿分点**：无放回同班配对、`0=0` 边界严谨性、未配对样本偏向极低点击端因此估计偏保守。

---

### Q11 · `A3 · Table 1` 最后一行 `410` 对的置信区间包含了 0，这是否推翻了你们的行为差异结论？
- **Judge Prompt**: *"In `Table 1`, the `410-pair` row has 95% intervals including zero. Doesn't that invalidate your behavioural claim?"*
  - **考官提问中文**：`Table 1` 里 `410` 对那一行的 95% 置信区间包含了 0，这岂不是推翻了你们的行为差异结论？
- **手指位置**：`A3 · Table 1（对比第 2、3、4 行）`
- **25s 英文满分回答**：
  > "Not at all — look at rows 2 and 3 of **Table 1** first. When we controlled for **pre-deadline clicks alone** (`664 pairs`, `−0.40d`) or **TMA marks alone** (`2,770 pairs`, `−0.32d`), **all intervals still excluded zero**. Only when **all three constraints** were stacked together did sample size drop **11-fold to 410 pairs**, tripling standard errors. Point estimates kept the **exact same direction** (`−0.28d`, `+0.22d`), so it marks the **statistical power boundary** rather than a sign reversal."
- **英文回答中文对照**：
  > “完全不会——请先看 **Table 1** 的第 2 行和第 3 行。当我们**单独控制截止前点击**（`664 对`，`−0.40 天`）或**单独控制 TMA 分数**（`2,770 对`，`−0.32 天`）时，**所有置信区间都仍然显著不含零**。只有把**三把尺子同时卡死**时，样本量才骤降 **11 倍到 410 对**，标准误放大三倍以上。即便如此，点估计依然保持**完全一致的正负方向**（`−0.28 天`、`+0.22 天`），所以这体现的是**统计功效边界**，而不是结论反转。”
- **拿分点**：用第 2、3 行证明单独控制皆显著，第 4 行是样本骤降导致的统计功效边界。

---

### Q12 · `Fig. 7` 里 `AAA` 课程的 AP 只有 `0.443`，比其他课（`0.65–0.68`）低很多，模型在 `AAA` 上是不是失效了？
- **Judge Prompt**: *"In `Fig. 7`, why is AP on course `AAA` only `0.443` while `DDD–FFF` are above `0.67`?"*
  - **考官提问中文**：在 `Fig. 7` 中，为什么 `AAA` 课程的 AP 只有 `0.443`，而 `DDD–FFF` 都在 `0.67` 以上？
- **手指位置**：`B3 · Fig. 7（指向 AAA 的灰色底条 vs 紫色增量条）`
- **20s 英文满分回答**：
  > "Look at the **grey baseline bar** for **AAA** in **Figure 7**! Average Precision's random baseline equals the course's **failure rate**, which is only about **14%** in `AAA` versus **30%+** in `DDD–FFF`. Relative to its own baseline, `AAA` gained **+0.30 AP** — more than **triple** random guessing, matching the lift across every other course."
- **英文回答中文对照**：
  > “请看 **Fig. 7** 中 **AAA** 的那段**灰色基线条**！AP 的随机基线就等于该门课的**真实挂科率**——`AAA` 只有约 **14%**，而 `DDD–FFF` 都在 **30% 以上**。相对于各自基线，`AAA` 的紫色净提升达到 **+0.30 AP**，是随机猜测的**三倍多**，与其他所有课程的提升幅度完全一致。”
- **拿分点**：指出 AP 基线随正例率变化，灰色底条 `0.14` 对比紫色提升 `+0.30`。

---

### Q13 · `Table 2` 为什么要汇报 Brier Score？概率校准（Calibration）准不准？
- **Judge Prompt**: *"Why did you include Brier score alongside AP and ROC AUC in `Table 2`?"*
  - **考官提问中文**：在 `Table 2` 中，除了 AP 和 ROC AUC，为什么还要额外汇报 Brier Score？
- **手指位置**：`B2 · Table 2 最后一列`
- **20s 英文满分回答**：
  > "AP and ROC AUC only test **ranking order**, whereas tutors also care whether a predicted `80%` risk truly means `80%` failure probability. **Brier score** measures **mean squared probability error** — lower is better. Both logistic regression (`0.1616`) and XGBoost (`0.1593`) stayed well calibrated, unlike Random Forest in our ablations which had much worse calibration error."
- **英文回答中文对照**：
  > “AP 和 ROC AUC 只检验**排序先后**，但助教也关心模型给出的 `80%` 风险概率是否真的对应 `80%` 的挂科率。**Brier Score** 衡量的就是**预测概率的均方误差**，越低越好。逻辑回归（`0.1616`）和 XGBoost（`0.1593`）都保持了很好的概率校准度，而我们消融实验里的随机森林校准误差则差得多。”
- **拿分点**：区分“排序指标（AP/AUC）”与“概率校准指标（Brier）”。

---

## 模块三 · Interpretation（结果解读、落地价值与局限性 · 10 分）
*官方 `9–10 分` 锚点：将数字转化为有洞察力的业务落地建议，并点出**具体而非泛泛**的失效场景。*

### Q14 · `[官方必考预设 Q3A]` 抛开指标数字，这项工作最有价值的实际落地结论是什么？方法在什么具体场景下会失效？
- **Judge Prompt**: *"Beyond the metrics, what is the most actionable takeaway — and where does your method break down?"*
  - **考官提问中文**：抛开指标数字不谈，这项研究最具有可操作性的实际结论是什么？方法在哪些具体场景下会失效？
- **手指位置**：`Fig. 8` → `Table 3` → `Conclusion`
- **30s 英文满分回答**：
  > "The main **actionable takeaway** is that universities don't need to wait for midterm grades or track student demographics: just **15% into a course**, combining submission status and study spacing lets tutors call the **Top 5% at 96.4% precision** (`Fig. 8`), using **Table 3** to tailor what they ask. Our method **breaks down in three concrete cases**: courses **without an early graded assignment** (like excluded module `GGG`), **offline learners** who download PDFs once and study off-platform, and **late-semester personal shocks** after Day +14."
- **英文回答中文对照**：
  > “最有价值的**落地结论**是：高校无需苦等期中成绩，也不用采集学生隐私背景标签——仅在**开课 15%** 的节点，结合作业提交状态与学习间隔，助教就能以 **96.4% 的精确率**联系风险最高的 **前 5% 学生**（**Fig. 8**），并按 **Table 3** 决定沟通切入点。我们的方法在**三个具体场景下会失效**：第一是**没有早期计分作业**的课程（比如被剔除的 `GGG`）；第二是一次性下载 PDF 后**离线自学**的学生；第三是发生在 **Day +14 之后**的学期中后期个人突发变故。”
- **拿分点**：落地建议具体，且给出 **3 个极其具体的失效场景**，绝不泛泛说“数据太少”。

---

### Q15 · `Fig. 8` 里 Top 5% 的 Recall 只有 `15.7%`，漏掉了 84% 的挂科生，实用价值够吗？
- **Judge Prompt**: *"In `Fig. 8`, `15.7%` recall means missing 84% of failing students. How is that useful in practice?"*
  - **考官提问中文**：在 `Fig. 8` 中，`15.7%` 的召回率意味着漏掉了 84% 的挂科生，这在实际中够用吗？
- **手指位置**：`B4 · Fig. 8（5% 红框 → 10% / 20% 曲线）`
- **25s 英文满分回答**：
  > "**15.7%** is actually right at the **mathematical ceiling**! Because **30.8%** of the holdout fails — **1,214 students** — a **5% shortlist** only has **197 slots**, so even a **100% perfect oracle** caps at `197 / 1,214 = 16.2%` recall. Hitting **190 of 197 (`96.4%` precision)** maximizes scarce **1-on-1 tutor phone calls**, while automated email nudges can expand along **Figure 8** to **Top 10% (`28.1%` recall)** or **Top 20% (`44.5%` recall)**."
- **英文回答中文对照**：
  > “**15.7%** 其实已经逼近**数学理论天花板**了！因为测试集总体挂科率是 **30.8%**（共 **1,214 名**挂科生），而 **Top 5% 名单**总共只有 **197 个名额**——哪怕是 100% 全知的神谕模型，最多也只能抓出 `197 / 1,214 = 16.2%` 的召回率。在 197 人里抓对 **190 人（96.4% 精确率）** 把稀缺的**一对一人工电话**用到了极致；如果要覆盖更多学生，只需要沿着 **Fig. 8** 扩到 **Top 10%（28.1% 召回）** 或 **Top 20%（44.5% 召回）** 发自动提醒邮件即可。”
- **拿分点**：`197 / 1,214 = 16.2%` 数学天花板反杀话术。

---

### Q16 · `[因果陷阱高压线！]` 既然挂科生活跃天数少（`4.11 vs 4.48`），学校能不能强制规定学生每天登录打卡来提高通过率？
- **Judge Prompt**: *"Since passing students log more active days at similar clicks (`Fig. 5`), should instructors mandate daily platform logins?"*
  - **考官提问中文**：既然同等点击下通过学生活跃天数更多（`Fig. 5`），老师是否应该强制要求学生每天登录平台打卡？
- **手指位置**：`Left Bottom · Conclusion`
- **20s 英文满分回答**：
  > "**Definitely not!** Our findings are **observational associations, not causal effects**. Mandating daily logins would just trigger **Goodhart's Law** — students clicking once to check a box without studying. Login spacing is a **diagnostic symptom** of self-regulation, which is why our **Conclusion** calls for a **prospective randomized trial** of supportive tutor outreach, not forced clicks."
- **英文回答中文对照**：
  > “**绝对不行！**我们的发现是**观察性关联，而不是因果效应**。强制每日登录只会触发**古德哈特定律（Goodhart's Law）**——学生每天点一下敷衍打卡却并不真学。登录节奏只是自律程度的**诊断信号**，所以我们在 **Conclusion** 中呼吁开展支持性助教回访的**前瞻性随机对照实验**，而不是强制刷点击。”
- **拿分点**：严守因果边界 + Goodhart's Law，彻底避开 Rubric `0–3 分` 的“相关当因果”红线。

---

### Q17 · `Table 3` 里为什么 `Profile C` 的 `Gap term` 是 `0.00`？为什么逻辑回归给 `Low–mid` 而 XGBoost 给 `Mid–high`？
- **Judge Prompt**: *"Walk me through `Profile C` in `Table 3` — why is its gap term zero, and why do the two models disagree?"*
  - **考官提问中文**：请解释一下 `Table 3` 里的 `Profile C`——为什么它的断联项（gap term）是 0，而两个模型给出的风险等级却不一致？
- **手指位置**：`Bottom Right · Table 3 (Row B vs Row C)`
- **25s 英文满分回答**：
  > "In our linear model, the engineered `Gap term` equals `(longest gap ÷ 14)` **only when work is missing**, so for **Profile C** — who **did submit** on time — that term switches to **0.00**, leaving linear risk at **Low–mid**. By contrast, **XGBoost's** tree splits condition jointly on *submitted = Yes* **and** *7-day post-deadline silence*, catching **post-submission disengagement** at **Mid–high** risk."
- **英文回答中文对照**：
  > “在线性模型里，我们构造的 `Gap term` 只有在**作业未交**时才等于 `最长断联天数 ÷ 14`；所以对于**按时交了作业**的 **Profile C**，这一项自动归为 **0.00**，导致线性模型只给到 **中低风险（Low–mid）**。相比之下，**XGBoost** 的决策树能联合判断*已提交 = Yes* **且** *截止后断联 7 天*，从而识别出这种**交完作业后的隐蔽脱节风险**，给出 **中高风险（Mid–high）**。”
- **拿分点**：精准拆解线性特征开关 vs 树模型自动联合分裂。

---

### Q18 · OULAD 里有年龄、贫困指数（IMD）、学历等人口统计学特征，为什么你们的预警模型不用它们？
- **Judge Prompt**: *"OULAD includes student demographics like age, education, and poverty band. Why leave them out of your model?"*
  - **考官提问中文**：OULAD 数据集里包含年龄、学历和贫困指数等人口统计学字段，为什么你们的模型不用这些特征？
- **手指位置**：`Methods` → `B4 · Fig. 8`
- **25s 英文满分回答**：
  > "Two reasons: **accuracy and fairness**. In our ablation tests, 44 demographic variables alone only reached **0.455 AP** (`56.9%` Top-5% precision), whereas pure window behaviour and submissions hit **96.4% Top-5% precision**. Excluding static demographics follows **data minimisation** — tutors flag students strictly for **actionable study behaviour**, never penalizing anyone for socioeconomic background."
- **英文回答中文对照**：
  > “有两个原因：**准确度与公平性**。在我们的消融实验中，仅用 44 维人口统计学特征只能达到 **0.455 AP**（Top 5% 精确率仅 `56.9%`），而纯靠窗口内行为与提交记录就能做到 **96.4% 的 Top 5% 精确率**。舍弃静态背景特征符合**数据最小化原则**——助教只针对**可干预的学习行为**触发预警，绝不因社会经济背景给学生贴标签。”
- **拿分点**：实证对比（`0.455 AP`）+ 算法公平性与数据最小化。

---

### Q19 · `Table 2` 小字提到 `"5 of 5 overlapping tests"`，5 次 80/20 随机切分测试集有重叠算不算局限性？
- **Judge Prompt**: *"Your `Table 2` note mentions five overlapping 80/20 splits. Doesn't test-set overlap weaken your evaluation?"*
  - **考官提问中文**：你们 `Table 2` 下方小字提到是 5 次有重叠的 80/20 划分，测试集存在重叠难道不会削弱评估说服力吗？
- **手指位置**：`B2 · Table 2 小字` → `B3 · Fig. 7` → `B4 · Fig. 8`
- **25s 英文满分回答**：
  > "We stated that explicitly for transparency: five repeated 80/20 student-grouped splits test **partition stability** rather than five independent p-values. That's why we **also** validated on **non-overlapping 5-fold GroupKFold (`0.670 AP`)**, a **single frozen 3,944-student holdout (`Fig. 8`)**, a **2013-to-2014 future split**, and **6 zero-overlap held-out courses (`Fig. 7`)**."
- **英文回答中文对照**：
  > “我们专门写出来正是为了保持方法透明：5 次重复的 80/20 学生分组划分检验的是**切分稳定性**，而非五个独立的假设检验 p 值。正因如此，我们还同步在**完全无重叠的 5 折 GroupKFold（`0.670 AP`）**、**单次冻结的 3,944 人独立留出集（Fig. 8）**、**2013 到 2014 未来跨年切分**以及 **6 门零重叠留出课程（Fig. 7）**上完成了交叉验证。”
- **拿分点**：主动透明披露 + 四重无重叠验证互证。

---

### Q20 · `[跨任务延展追问]` 如果下学期港科广（HKUST-GZ）开一门**全新课程**，没有任何往届挂科标签，你们的模型怎么直接用？另外在报告的点击分层里簇数 $k$ 怎么定的？
- **Judge Prompt**: *"How would this deploy on a brand-new course with zero historical labels? And if you grouped click volumes, how did you pick cluster count $k$?"*
  - **考官提问中文**：如果下学期开一门没有任何历史挂科标签的全新课程，你们的模型怎么直接部署？另外在分组点击量时，簇数 $k$ 是怎么确定的？
- **手指位置**：`B3 · Fig. 7 (AAA–FFF)`
- **25s 英文满分回答**：
  > "For a **brand-new course**, **Figure 7** already proves **zero-shot transfer**: every `AAA–FFF` bar was trained **without any records from that target course**, using relative timing around its first assignment deadline (`+0.28 to +0.43 AP` lift). And when stratifying positive post-deadline clicks in our report, we isolated `0-click` records first and ran **outcome-blind 1D K-means** on `log(1 + clicks)` across $k = 2..5$, picking **$k = 2$ (Low `1–42`, High `43+`)** via peak **silhouette score (`0.583`)**."
- **英文回答中文对照**：
  > “对于**零历史标签的全新课程**，**Fig. 7** 已经验证了**零样本跨课迁移能力**：`AAA–FFF` 中的每一条都是**在完全不看目标课程任何训练记录**的情况下，仅靠相对首次作业截止日的时间特征跑出来的（均实现 `+0.28` 到 `+0.43 AP` 提升）。至于分层点击量时簇数 $k$ 的确定，我们先单独隔离了 `0 点击`群体，然后对正点击量做 **log(1 + clicks) 变换后的盲结局一维 K-means**（遍历 $k = 2..5$），最终根据最高的**轮廓系数（Silhouette = `0.583`）**选定 **$k = 2$**（低活跃 `1–42` 次、高活跃 `43+` 次）。”
- **拿分点**：前半句解答新课冷启动（`Fig. 7` LOMO），后半句顺带覆盖官方 Part 2 Clustering 追问（盲结局 `log(1+x)` + 轮廓系数 `0.583` 选 $k=2$）。
