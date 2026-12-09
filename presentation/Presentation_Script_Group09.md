# Group 09 · Roadshow Presentation Script (`~3 min 20 sec` @ `90 wpm` · 自然叙事版)

> [!IMPORTANT]
> **时长与语速校准（上限 `3 分 30 秒` · 语速 `90 词/分钟`）**
> - **口播纯词数**：约 **`290 词`**（不含括号内动作提示）。
> - **实测总用时**：按 **`90 词/分钟`** 自然交流语速朗读纯文本约 **`3 分 13 秒`**，加上文内 **`7 处顺手点图的自然停顿（约 10–12 秒）`**，总用时稳稳落在 **`3 分 23 秒 – 3 分 25 秒`**（略快一点 `95 wpm` 则是 **`3 分 13 秒`**），从容不赶、严格控制在 `3:30` 以内。
> - **衔接逻辑**：全程不生硬报模块号，顺着视线“左栏问题 → 中栏同点击对比与边界 → 右栏组合预测与名单 → 底部助教沟通表”自然递进，像讲一个完整的故事。

---

## 1. 英文自然连贯逐字稿（Conversational Script）

### Scene 1 · 从早期的点击差距引出问题 (`[0:00–0:51]` · *Left Column: Title → Fig. 1–4*)

**[Gesture to Title & Fig. 1–3]**  
Hi everyone, we’re Group 09.  
Across **19,806** Open University enrolments in **19 offerings**, we studied a **28-day window** around the first assignment deadline — just **15 percent** into a course, when tutors still have time to help. `[pause]`  

**[Move down to Fig. 2 & Fig. 4]**  
Naturally, passing students clicked more than twice as much as failing students.  
That made us wonder: if two classmates make the **same number of clicks**, do their study habits still differ — and can early logs warn tutors in time? `[pause]`

---

### Scene 2 · 同等点击量下的行为节奏与真实边界 (`[0:51–1:49]` · *Middle Column: Fig. 4 → Fig. 5–6 → Table 1*)

**[Slide hand from Fig. 4 across to Fig. 5 & Fig. 6]**  
To test that first idea, we paired **4,768** failed and passed classmates at about **73 clicks** each.  
Even with equal clicks, failing students spread visits over **fewer active days** — **4.11 versus 4.48** — left longer silent gaps, and submitted later across **all 19 offerings**. `[pause]`  

**[Move down to Table 1]**  
Still, once we also matched on **assignment marks** in **Table 1**, intervals across the remaining **410 pairs** crossed zero.  
So study rhythm is real, yet modest alone — leading us to ask how clicks, pacing, and submissions predict risk **together**. `[pause]`

---

### Scene 3 · 从特征组合到 96.4% 精确率的预警名单 (`[1:49–2:40]` · *Right Column: B1 → Table 2 → Fig. 7–8*)

**[Move to Top Right: B1 & Table 2]**  
Looking right, **submission timing** gave the biggest jump in Average Precision, with activity timing adding further lift.  
In **Table 2**, **XGBoost** beat logistic regression — reaching **0.679 AP without marks**, usable right at window end, and **0.720** with retrospective marks. `[pause]`  

**[Move down to Fig. 7 & Fig. 8]**  
Better yet, our mark-free model transferred across **all six held-out courses**; and in **Figure 8**, contacting the **highest-risk 5 percent** — **197 students** — caught **190 failures**, or **96.4 percent precision**. `[pause]`

---

### Scene 4 · 两线合流：先找谁、问什么 (`[2:40–3:25]` · *Bottom Right Table 3 → Bottom Left Conclusion*)

**[Drop straight down from Fig. 8 to Table 3]**  
With that shortlist in hand, **Table 3** brings both threads together: **prediction** tells tutors **who** to call first, while **behaviour** hints at **what** to ask. `[pause]`  

**[Point to Row B & Row C in Table 3, then glance at Conclusion]**  
Both models flag **missing work with a ten-day gap**, whereas **XGBoost** also catches students who **submitted on time, yet vanished for seven days**.  
Next, a **prospective trial** can test whether outreach improves pass rates. Thank you!

---

## 2. 中文口语对照（排练对词 & 顺承脉络）

- **Scene 1（左栏 `Fig. 1–4`，约 50 秒）**：  
  大家好，我们是第 9 组。在网课早期，助教最希望趁还来得及的时候发现学习吃力的同学。我们基于 19 个教学班的 **19,806 条**选课记录，聚焦在第一次作业截止日前后的 **28 天窗口**——这只占整门课前 **15%** 的进度。很自然地，通过学生的平均点击量是挂科生的两倍多。这让我们好奇：**如果同班两个同学的点击总数完全一样，他们的学习习惯还会有差别吗？而这些早期记录又能多及时地给助教预警？**
- **Scene 2（中栏 `Fig. 5–6` → `Table 1`，约 56 秒）**：  
  为了验证第一个想法，我们在同班级内配出了 **4,768 对**点击量都在 **73 次**左右的挂科与通过同学。哪怕总点击量拉平，挂科生的**活跃天数依然更少（4.11 对 4.48 天）**，中间断联更长、交作业更晚，而且这个方向在**全部 19 个班级一致成立**。不过在 `Table 1` 里把**作业分数**也一起拉平后，只剩 **410 对**样本，置信区间跨过了零。换句话说，单看学习节奏信号虽真但幅度温和——所以我们顺理成章追问下一步：**把点击量、学习节奏和交作业情况合在一起，能把风险预测做到多准？**
- **Scene 3（右栏 `B1` → `Table 2` → `Fig. 7–8`，约 54 秒）**：  
  看右边这一栏，加入**作业提交时间**带来了最大的一波 AP 提升，行为节奏在此基础上进一步加分。在 `Table 2` 中，**XGBoost** 稳定领先逻辑回归——**不带分数时达到 0.679 AP**（窗口结束当天就能跑），事后**补上分数则升到 0.720**。更关键的是，这个不依赖分数的模型成功迁移到了**全部 6 门留出课程**；而在 `Fig. 8` 中，如果助教只联系风险最高的 **前 5%（197 人）**，就能抓出 **190 名真实挂科生**，精确率高达 **96.4%**。
- **Scene 4（右下 `Table 3` → 左下 `Conclusion`，约 44 秒）**：  
  拿到了这份名单，正下方的 `Table 3` 就把我们两边的工作串了起来：**预测模型**告诉助教**先打给谁**，**行为画像**提示助教**电话里问什么**。比如两个模型都会标出“没交作业又断联十天”的同学，而 **XGBoost** 还能额外抓出“按时交了作业、交完却消失七天”的人。由于目前属于观察性发现，下一步最自然的就是做一场**前瞻性助教干预实验**。谢谢大家，欢迎提问！

---

## 3. 答辩高频 Q&A（`@ 90 wpm` · 每题约 25 秒）

1. **Q: Did your main model use TMA marks?（主模型用没用第一次作业分数？）**  
   > "We tested both in **Table 2**. Because OULAD doesn't record when grades are released to students, our **real-time main model** in **Figures 7 and 8** uses **submission timing without marks** (`0.679 AP`). Adding marks **retrospectively** lifts AP to **0.720**."
2. **Q: How did you prevent data leakage?（怎么防数据泄漏？）**  
   > "Every click and submission was strictly cut off at **Day +14** — so a Day +15 hand-in still counted as **missing**. We also grouped all **80/20 splits by student ID**, so repeat students never crossed train and test."
3. **Q: Why is Top-5% recall 15.7%?（为什么 Top 5% 召回率是 15.7%？）**  
   > "Early tutor time is limited, so **Top 5%** prioritizes reliability — **190 out of 197** contacted students truly fail (`96.4%` precision). With more TA capacity, expanding to **Top 10%** nearly doubles recall to **28.1%** while keeping **86.5% precision**."
