# Group 09 · AIAA 3111 官方预设 Q&A 与核心答辩问答（中英双语版）

> [!IMPORTANT]
> **现场使用说明（`2 分钟 Q&A` · `30 / 50 分`）**
> - **完全对齐最终海报**：所有图号（`Fig. 1–8`）、表号（`Table 1–3`）与模型归属均严格核对最终海报 PDF（**`Fig. 7` 和 `Fig. 8` 为纯 `M2` 无分数逻辑回归**；**`XGBoost` 在 `Table 2` 与 `Table 3` 中作为非线性对照与交互探测器**；海报不涉及聚类）。
> - **语速与时长**：每题英文回答约 `40–55` 词，按 `90 词/分钟` 约 **25–30 秒**，恰好能让考官在 2 分钟内问完 `2–3` 题。

---

## 一、官方 Rubric 第 2 页预设原题（必背 7 题）

### 1. Q1A · 模型与特征选择（Project Understanding）
- **考官原题**：*"Why did you choose this model/representation over simpler baselines? What preprocessing step mattered most?"*  
  *(为什么选这个方法/特征表示而不是更简单的基线？数据预处理里最关键的一步是什么？)*
- **手指位置**：`Fig. 1` → `B1` → `B4 底部文字` → `Table 3`
- **25s 英文回答**：
  > "Because different OULAD courses follow different schedules, our **most critical preprocessing step** in **Figure 1** was anchoring **Day 0** at the **first weighted TMA deadline** and masking everything after **Day +14**. For representation, our **compact 28-day spacing and submission summaries** beat the click-total baseline (`0.613 → 0.670 AP` in **B1**) and even beat a daily-click neural net (`0.661 vs 0.547 AP` in **B4**), while staying interpretable in **Table 3**."
- **中文对照**：
  > “由于不同 OULAD 课程进度不同，我们在 **Fig. 1** 中**最关键的预处理**，是把 **Day 0** 锚定在**首次计分 TMA 截止日**，并遮蔽 **Day +14** 之后的一切记录。在特征表示上，我们紧凑的 **28 天节奏与提交汇总特征**既击败了纯点击基线（**B1** 中 `0.613 → 0.670 AP`），也击败了日点击神经网络（**B4** 中 `0.661` 对比 `0.547 AP`），同时在 **Table 3** 中保持了助教可直接看懂的可解释性。”

---

### 2. Q1B · 数据坑与真实性检验（Project Understanding）
- **考官原题**：*"Walk me through one specific data challenge you hit (missingness, imbalance, noise, leakage) and how you fixed it."*  
  *(在这个数据集上遇到的一个具体数据坑是什么，怎么处理的？)*
- **手指位置**：`Fig. 1` → `Fig. 3`
- **25s 英文回答**：
  > "Our biggest challenge was **late-submission timestamp leakage**. OULAD stores one final submission date, so a **Day +16** hand-in would leak future behaviour into a **Day +14** model. We fixed it with strict **as-of Day +14 masking** — coding post-window submissions as **missing** — and verified zero leakage with a **label-permutation test**, where AP dropped right back to the **30.8% base rate**. We also dropped module **GGG** because its TMAs had **zero weight**."
- **中文对照**：
  > “我们遇到的最大坑是**迟交作业的时间戳泄漏**。OULAD 只保留一个最终提交日期，如果学生 **Day +16** 才补交，直接读该字段会把未来信息泄漏给 **Day +14** 模型。我们用严格的 **Day +14 时点遮蔽**修复了它——把窗口后的提交一律记为**未交（missing）**，并用**标签置换检验**确认零泄漏：打乱标签后 AP 立刻跌回 **30.8% 的基线**。同时我们还剔除了 TMA 权重为 **0%** 的 **GGG** 课程。”

---

### 3. Q2A · 图表自证与公平对比（Answers & Evidence）
- **考官原题**：*"Point to one figure or table on your poster—how do you know the gain isn't noise or an unfair comparison?"*  
  *(指着海报上某张图/表说说：怎么证明提升不是偶然波动或不公平对比？)*
- **手指位置**：`Fig. 6` & `Fig. 5` → `Table 2` & `Fig. 7`
- **30s 英文回答**：
  > "Look at **Figure 6** and **Table 2**. In **Figure 6**, after pairing within `5%` of clicks inside the **same offering**, failing students had fewer active days and longer gaps in **all 19 out of 19 offerings**, with **Figure 5's 95% bootstrap intervals** excluding zero. In **Table 2**, logistic regression and XGBoost ran on the **exact same five student-grouped splits** — XGBoost won **5 of 5** — and **Figure 7** confirmed gains across **all 6 unseen courses**."
- **中文对照**：
  > “请看 **Fig. 6** 和 **Table 2**。在 **Fig. 6** 中，我们在**同班级内**按 `5%` 点击误差配对后，挂科生在**全部 19 个班级里的每 1 个**都表现为活跃天数更少、断联更长，**Fig. 5** 的 **95% Bootstrap 区间**也不含零。在 **Table 2** 中，逻辑回归与 XGBoost 在**完全相同的 5 次学生分组切分**上公平对比，XGBoost **5 次全胜**；且 **Fig. 7** 验证了在**全部 6 门未见课程**上都稳定超出基线。”

---

### 4. Q2B · 最意外或失败的消融实验（Answers & Evidence）
- **考官原题**：*"Which baseline or ablation result surprised you most, or failed before you reached your final result?"*  
  *(哪个消融/对比实验最出乎意料，或最终结果前踩过什么失败实验？)*
- **手指位置**：`B4 底部文字` → `A3 · Table 1 最后一行`
- **30s 英文回答**：
  > "Two surprises stand out. First, at the bottom of **B4**, a **neural network on 14-day daily click sequences** only reached **0.547 AP** — far below our compact summaries at **0.661** — and adding **20 VLE resource types** added zero gain. Second, in **Table 1**, once we matched on **both prior clicks and TMA marks**, sample size shrank to **410 pairs** and behavioural intervals crossed zero, showing pacing is real but secondary to completion."
- **中文对照**：
  > “有两个最出乎意料的结果。第一，在 **B4 底部**，我们原本用 **14 天每日点击序列训练的神经网络**只拿到 **0.547 AP**，远低于紧凑汇总特征的 **0.661**，且加入 **20 维资源类型**也是零增益。第二，在 **Table 1** 中，当同时严格匹配**前段点击和 TMA 分数**时，样本缩水到 **410 对**且行为指标置信区间跨零，说明节奏信号真实存在，但次于作业完成情况。”

---

### 5. Q3A · 落地结论与失效边界（Interpretation）
- **考官原题**：*"Beyond the metrics, what is the most actionable takeaway—and where does your method break down?"*  
  *(抛开指标数字，最有价值的实际结论是什么？方法在什么场景下会失效？)*
- **手指位置**：`Fig. 8` → `Table 3` → `Conclusion`
- **30s 英文回答**：
  > "The actionable takeaway is that **15% into a course**, without waiting for grades or using demographics, tutors can contact the **Top 5% at 96.4% precision** (**Figure 8**) and use **Table 3** to decide what to ask. Our method **breaks down in three cases**: courses **without an early graded assignment** (like `GGG`), **offline learners** who download files once, and **late-semester shocks** after Day +14."
- **中文对照**：
  > “最有价值的实际结论是：在**开课仅 15%** 时，无需等待成绩或采集隐私背景，助教就能以 **96.4% 的精确率**联系风险最高的 **前 5% 学生**（**Fig. 8**），并用 **Table 3** 决定具体沟通问题。我们的方法在**三种场景下会失效**：**没有早期计分作业**的课程（如 `GGG`）、一次下载后**离线自学**的学生，以及发生在 **Day +14 之后**的学期后期突发变故。”

---

### 6. Part 2 · Classification 分类任务追问（高频）
- **考官原题**：*"How did you split train/test to prevent data leakage, and why choose this metric (e.g., F1 / AUC vs. Accuracy)?"*  
  *(怎么划分训练/测试集防止数据泄露？为什么选这个指标而不是 Accuracy？)*
- **手指位置**：`Methods · B` → `Top KPI 1 & 4` → `Fig. 8`
- **25s 英文回答**：
  > "We **grouped all 80/20 splits and holdouts by student ID** so students enrolled in multiple offerings never leaked across train and test, and also tested **year-to-year** and **leave-one-course-out** splits. Since only **30.8%** fail, predicting everyone passes already yields **69.2% accuracy** while catching zero failures; **Average Precision** directly measures **failure concentration at the top of a tutor's shortlist** across outreach budgets."
- **中文对照**：
  > “我们**按学生 ID 分组隔离所有 80/20 划分和留出集**，确保跨班选课的学生绝不会同时出现在训练与测试集，并额外做了**跨年**和**留一课程**切分。由于只有 **30.8%** 的学生挂科，全猜通过也能有 **69.2% 的准确率**却一个挂科生都抓不到；而 **Average Precision（AP）** 能直接衡量在不同助教预算下**高风险名单头部的挂科集中度**。”

---

### 7. Part 2 · Pattern Mining 行为模式追问（备选）
- **考官原题**：*"How did you filter out trivial high-support rules—what makes your top patterns non-obvious?"*  
  *(怎么过滤显而易见的高频废规则？挖出的核心模式哪里出乎意料？)*
- **手指位置**：`Fig. 4` → `Fig. 5` → `Table 3 (Row C)`
- **25s 英文回答**：
  > "The trivial pattern in **Figure 4** is simply that failing students click less overall (`59.8 vs 136.8`). To filter out raw volume, we **matched failed and passed students 1-to-1 within 5% of clicks** (~`73` each). Two **non-obvious patterns** emerged: even at equal clicks, failing students still logged fewer active days (`4.11 vs 4.48` in **Figure 5**) across **all 19 offerings**, and in **Table 3 Profile C**, even on-time submitters carried elevated risk if followed by a **7-day silence**."
- **中文对照**：
  > “**Fig. 4** 里显而易见的‘废规则’只是挂科生总点击更少（`59.8` 对比 `136.8`）。为了过滤掉单纯的点击量差异，我们按 **`5%` 误差一对一配平了点击量**（均约 `73` 次）。由此挖出的两个**反直觉模式**是：哪怕总点击完全一样，挂科生在**全部 19 个班级**依然活跃天数更少（`4.11 vs 4.48`，**Fig. 5**）；而且在 **Table 3 的画像 C** 中，哪怕按时交了作业，只要交完后**连续 7 天断联**，依然存在中高挂科风险。”

---

## 二、海报结构与核心数字高频追问（补充 5 题）

### 8. 为什么 `Fig. 8` Top-5% 的 Recall 只有 `15.7%`？
- **考官追问**：*"Why is your Top-5% recall only 15.7%? Doesn't that miss 84% of failing students?"*
  *(为什么 Top 5% 的召回率只有 15.7%？这不是漏掉了 84% 的挂科生吗？)*
- **手指位置**：`B4 · Fig. 8`
- **25s 英文回答**：
  > "Actually, **15.7%** is right at the **mathematical ceiling**! Because **30.8%** of the class fails (`1,214` students), a **5% shortlist** only has **197 slots** — so even a **100% perfect oracle** caps at `197 / 1,214 = 16.2%` recall. Catching **190 of 197 (`96.4%` precision)** maximizes scarce 1-on-1 tutor calls, while automated nudges can expand along **Figure 8** to **Top 10% (`28.1%` recall)** or **Top 20% (`44.5%` recall)**."
- **中文对照**：
  > “其实 **15.7%** 已经贴近**数学理论天花板**了！因为测试集挂科率是 **30.8%**（共 `1,214` 名挂科生），而 **5% 名单**总共只有 **197 个名额**——哪怕是 100% 全知的神谕模型，最多也只能达到 `197 / 1,214 = 16.2%` 的召回率。在 197 人里抓对 **190 人（96.4% 精确率）**把宝贵的一对一电话用到了极致；若想覆盖更多人，沿 **Fig. 8** 扩到 **Top 10%（28.1%）** 或 **Top 20%（44.5%）** 发自动提醒即可。”

---

### 9. 为什么采用 `Line A + Line B` 双线构造？
- **考官追问**：*"Why did you design two separate lines (`Line A` and `Line B`) instead of one unified model?"*
  *(为什么设计 Line A 和 Line B 两条线，而不是只做一个统一模型？)*
- **手指位置**：`Methods · Two analyses` → `Bottom Right · Table 3`
- **20s 英文回答**：
  > "Neither line alone is enough. **Line B** tells tutors **who** to contact first (`96.4%` precision in **Fig. 8**), but a risk score alone doesn't tell you **why**. **Line A** strips out raw click volume through 1-to-1 matching to reveal **how** failing students differ in spacing and submission (**Fig. 5**). Together in **Table 3**, prediction sets the shortlist, while behaviour tells tutors what to ask."
- **中文对照**：
  > “单靠哪一条线都不够。**Line B** 告诉助教先找谁（**Fig. 8** 中 `96.4%` 精确率），但光有风险分不知道原因；**Line A** 通过 1:1 配对剥离点击总量，看清挂科生在节奏和交作业上的差异（**Fig. 5**）。两者在 **Table 3** 合流后，预测定名单，行为定沟通重点。”

---

### 10. `Fig. 8` 用的是逻辑回归还是 XGBoost？XGBoost 在项目里起什么作用？
- **考官追问**：*"Does Figure 8 use logistic regression or XGBoost? And what role does XGBoost play?"*
  *(Fig. 8 用的是逻辑回归还是 XGBoost？XGBoost 在你们项目里是什么角色？)*
- **手指位置**：`B4 · Fig. 8` → `B2 · Table 2` → `Table 3 (Row C)`
- **25s 英文回答**：
  > "**Figure 8** and **Figure 7** both use our deployable **M2 mark-free logistic regression** — proving even a clean linear model hits **96.4% Top-5% precision**. **XGBoost** serves as our **non-linear benchmark and interaction detector** in **Table 2**: winning **5 of 5 splits** by `+0.0073 AP`, it verifies real non-linear interactions — like **Profile C in Table 3** (`submitted = Yes` yet `7-day silence`) — while showing our linear features already capture most of the signal."
- **中文对照**：
  > “**Fig. 8** 和 **Fig. 7** 使用的都是可部署的 **M2 无分数逻辑回归**——证明哪怕是简洁的线性模型也能做到 **96.4% 的 Top 5% 精确率**。**XGBoost** 在 **Table 2** 中作为**非线性对照与交互探测器**：它在 5 次切分中全胜 `+0.0073 AP`，既验证了非线性交互确实存在（比如抓出 **Table 3** 中‘已交作业但随后 7 天静默’的**画像 C**），也说明我们的线性特征已经捕获了绝大部分核心信号。”

---

### 11. 为什么 `Line A` 按 TMA **截止后 14 天** 配对，而不是截止前 14 天？
- **考官追问**：*"Why did Line A match clicks over the 14 days after the TMA deadline instead of before it?"*
  *(为什么 Line A 按 TMA 截止后的 14 天配对，而不是截止前？)*
- **手指位置**：`Methods · A` → `A3 · Table 1 (Row 2)`
- **20s 英文回答**：
  > "Before the deadline, cramming inflates everyone's clicks; the **14 days after submission** have no immediate deadline and best expose self-regulated pacing. Still, in **Table 1 (Row 2)** we also restricted **pre-deadline clicks within 20%** across **664 pairs**, and failing students still logged `−0.40` fewer active days."
- **中文对照**：
  > “截止前所有人都在考前突击，点击量普遍被拉高；而**交完作业后的 14 天**没有紧迫死线，最能暴露学生的真实自律节奏。同时，我们在 **Table 1 第 2 行**也进一步把**截止前点击控制到 `20%` 以内**（`664` 对），挂科生依然显著少 `0.40` 个活跃天。”

---

### 12. 既然挂科生活跃天数少，学校能不能强制规定每天登录打卡？（因果红线题）
- **考官追问**：*"Since passing students log more active days (`Fig. 5`), should instructors mandate daily logins?"*
  *(既然同等点击下通过学生活跃天数更多，老师该不该强制每天登录打卡？)*
- **手指位置**：`Left Bottom · Conclusion`
- **20s 英文回答**：
  > "**Definitely not!** Our findings are **observational associations, not causal effects**. Mandating daily logins would just trigger **Goodhart's Law** — students clicking once without studying. Login spacing is a **diagnostic symptom**, which is why our **Conclusion** calls for a **prospective trial** of supportive outreach, not forced clicks."
- **中文对照**：
  > “**绝对不行！**我们的发现是**观察性关联，而非因果效应**。强制每日打卡只会触发**古德哈特定律**——学生点一下应付打卡却并不真学。登录节奏只是**诊断信号**，所以我们在 **Conclusion** 中呼吁开展支持性助教回访的**前瞻性实验**，而不是强制刷点击。”
