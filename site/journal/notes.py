# Bilingual prose and inline HTML keep their punctuation and paragraph breaks.
# ruff: noqa: E501, RUF001
"""Each note has a single route and evidence date. Pairs are Chinese, English."""

NOTES = [
    dict(
        slug="individual-response",
        date="2026-12-16",
        tag=("个体响应", "Individual responses"),
        title=("起点不同，反应就不同吗？", "Different starting points, different responses?"),
        lead=(
            "两个人的成绩相差十分。多练一小时，两人都能提高两分。模型能把原来的差距和练习带来的变化分开吗？",
            "Two students start ten points apart. An extra hour of practice gives each of them two points. Can a model tell the initial gap apart from the effect of practice?",
        ),
        body=[
            ("## 把两条平行线交给模型", "## Two parallel lines"),
            (
                "上面的分数是个例子。实验里，我们用直线生成两个人的记录。两条线的高度不同，斜率相同。让两人从同一个条件值出发，走同样一步，比较各自预测值的变化。即使两人的预测值相差很大，变化量之差也应该为零。",
                "The students are an illustration. In the experiment we generated records for two people using lines with different intercepts and the same slope. We moved both people the same distance from the same starting condition. Their predicted outcomes could be far apart, but the difference between their changes should be zero.",
            ),
            (
                "我们固定 TabU V15a 第 128 步的权重，把能说明斜率的历史记录交换一次，保留各自的身份、基线证据和待预测的条件。只要交换前或交换后，两人的预测变化量之差的绝对值超过步长绝对值的 20%，就记一次误报。每组 32 个这样的合成场景，每个场景最多记一次。",
                "We froze TabU V15a at step 128. We swapped the histories that carried information about slopes, keeping identities, baseline evidence and test conditions fixed. If the absolute gap between the two predicted changes exceeded 20% of the absolute step size in either version, we counted a false positive. Each of the 32 synthetic cases in a batch counted at most once.",
            ),
            "@dots",
            ("## 先扣掉每个人的起点", "## Subtracting a personal baseline"),
            (
                "每个人在起点都有两条已知记录，另一个条件分别取 −1 和 +1。在这个构造里，两次观测的均值恰好给出个人基线。我们先从已知结果中减去它，用剩下的偏差拟合最后一步预测，再把基线加回去。两个预测值作差时，加回的常数会抵消。真正改变预测的是重新拟合这一步，其中也包括重新标准化。",
                "Each person has two observed records at the starting condition, with another variable set to −1 and +1. Their average gives the personal baseline by construction. We subtracted it from the observed targets, fitted the final predictor to the deviations and added the baseline back. The added constant cancels when we take the difference. Refitting the predictor, including its normalization, is what can change the response.",
            ),
            (
                "第一批里，原有的 20 次误报消除了 16 次，又出现 1 次新误报。我们固定做法，用同一个生成器换一个随机种子，再试一批。误报从 19 次降到 4 次，其中有 2 次是新出现的。",
                "In the first batch we removed 16 of the original 20 false positives and introduced one. We fixed the procedure and changed the random seed of the same generator. False positives fell from 19 to four in the second batch, including two new ones.",
            ),
            ("## 如果两人真的往相反方向变化呢？", "## What if the slopes really do differ?"),
            (
                "另两组各 32 个场景中，两个人的斜率一正一负。交换历史前后，两种方法都在每组 32 题中全部判对响应排序和交换方向。可在第二批，真实的变化量之差平均绝对值是 2.398，扣除基线后模型只给出 0.954。",
                "In two more sets of 32 cases the slopes had opposite signs. Both methods got the ordering and the direction of transfer right in every case, before and after the swap. Yet in the second batch the true gap in changes averaged 2.398 in absolute value. The centered predictor recovered only 0.954.",
            ),
            "@errors",
            (
                "我们事先要求误报减少，同时真实差异的幅度误差不能增加。第二批里，后一个条件没有通过。增幅很小，还不足以判断平均而言是否会变差。我们暂时保留这项改动，下一步要看缺少成对基线记录时还能保留多少收益。",
                "We had required fewer false positives with no increase in error on genuinely different responses. The second condition failed in the replication. The small increase alone tells us little about the population effect. We are keeping the method as a candidate and want to test it when paired baseline records are missing.",
            ),
            (
                "## 12 月 16 日补记 · 两人在哪里留下过记录？",
                "## 16 December · Where were the observations made?",
            ),
            (
                "我们重新分析了第一批保存的预测，把步长缩到原来的 1/32，单独看原始读出。两个人过去在相同条件点留下记录时，16 个场景里误报 1 次。条件点错开时，16 个场景里误报 13 次。两组场景还可能有其他不同，接下来值得固定同一对人，只改变取样位置。这些无噪声的合成实验还不能告诉我们模型在真实人群中的表现。",
                "We revisited saved predictions from the first batch at 1/32 of the original step size, using the original predictor alone. When the two histories covered matching conditions, we counted one false positive in 16 cases. When the conditions were offset, we counted 13 in 16. Other differences between the groups could matter. A cleaner test would vary only the observation locations for the same pair. These noise-free synthetic cases tell us little about performance in real populations.",
            ),
        ],
    ),
    dict(
        slug="training-curves",
        date="2026-12-14",
        tag=("训练规模", "Training scale"),
        title=("再训 4,096 步，还能提高多少？", "What do another 4,096 steps buy?"),
        lead=(
            "从 4,096 步到 16,384 步，三条训练曲线的终点都比起点高。只看最后一段，结论就分开了。",
            "All three runs finished above their starting scores when we extended training from 4,096 to 16,384 steps. The final stretch tells a different story.",
        ),
        body=[
            ("## 沿着同一条曲线读", "## Following one run at a time"),
            (
                "每一步用 32 张合成表。到第 4,096 步，每条训练线已见过 131,072 张表。再训练 12,288 步，总数达到 524,288。我们在五个保存点上，用真实表中已知结果的行作参照，预测其他行的数值。",
                "Each update used 32 synthetic tables. At step 4,096 each run had seen 131,072 tables. Another 12,288 updates brought that count to 524,288. At five checkpoints we gave each model labeled rows from a real table and asked it to predict numerical outcomes on other rows.",
            ),
            "@curves",
            ("## 三个面板，三种读法", "## Three panels, three readings"),
            (
                "在 Dev48 的 12 张回归表上，TabSil FULL 的平均 R² 从 0.7110 升到 0.7232，最后 4,096 步只增加 0.0006。如果只看这里，很容易觉得它已经快到平台期了。",
                "On the 12 regression tables in Dev48, mean R² for TabSil FULL rose from 0.7110 to 0.7232. Only 0.0006 of that gain came in the last 4,096 steps. On this evidence alone it would be easy to call a plateau.",
            ),
            (
                "把图切到 Blind30-v2，同一段却增加了 0.0071。这里甚至有一次先退后进。第 8,192 步的 0.7473 还略低于起点 0.7480，终点却到了 0.7692。",
                "Switch to Blind30-v2 and the same stretch adds 0.0071. There is even a reversal earlier in the run. At 8,192 steps the score of 0.7473 sat just below the starting value of 0.7480. It finished at 0.7692.",
            ),
            (
                "Blind20 的 8 张回归表上，最后一段 TabSil FULL 增加 0.0064，Kumo Small 和 Lattice FULL 分别回落 0.0019 和 0.0010。只比首尾会漏掉这些回落。我们还没有多次独立训练来估计这些小变化的波动范围。",
                "On the eight regression tables in Blind20, TabSil FULL gained 0.0064 in the last stretch. Kumo Small lost 0.0019 and Lattice FULL lost 0.0010. Comparing only the endpoints hides both dips. We lack independent repeats to establish how much these small differences vary.",
            ),
            ("## 预算还差一把尺子", "## What the budget leaves out"),
            (
                "三组都是我们从头训练的实验版本。参数量分别约为 2.22 亿、2,847 万和 3,834 万，优化器配置和合成数据也有差别。相同的表数可能耗费很不一样的时间。要决定下一批算力花在哪里，我们还需要比较每小时能换来多少改善，并在提前留出的新表上检验停止时机。",
                "These are our own runs from scratch. TabSil FULL, Kumo Small and Lattice FULL have about 221.55M, 28.47M and 38.34M parameters respectively. Optimization settings and data generators vary too. Equal table counts can cost very different amounts of time. To allocate the next block of compute we need gains per hour and a stopping rule tested on fresh tables.",
            ),
        ],
    ),
    dict(
        slug="shared-budget",
        date="2026-12-14",
        tag=("联合训练", "Joint training"),
        title=(
            "分类和回归，该共用一个模型吗？",
            "Should classification and regression share a model?",
        ),
        lead=(
            "同一份权重既能预测房价，也能判断类别。为了学会第二种任务，模型少看了一半回归表。这笔账该怎么算？",
            "One set of weights can predict a price and assign a class. To learn the second task the model saw half as many regression tables. How should we count that cost?",
        ),
        body=[
            ("## 同样的总数，不同的练习量", "## The same total, different practice"),
            (
                "我们给两组 TabSil FULL 各 4,096 步。纯回归组练习了 131,072 张回归表。联合组逐步交替做分类和回归，各练习了 65,536 张。联合组在 Dev48 的 29 张二分类表上取得平均 AUC 0.8016，同一份权重也能做回归。",
                "We gave both TabSil FULL runs 4,096 updates. One saw 131,072 regression tables. The other alternated between classification and regression on successive steps, seeing 65,536 tables of each kind. The joint model reached a mean AUC of 0.8016 on the 29 binary classification tables in Dev48. The same weights also handled regression.",
            ),
            "@joint",
            (
                "三个面板的回归均值都下降了。可能是任务之间互相干扰，也可能只是联合组少练了一半回归。要分清两者，可以再看一个只练 65,536 张表的纯回归组，并让两组看到同样的回归样本。这会回答另一个问题，代价是两组训练的总步数不同。",
                "Mean regression scores fell on all three panels. Task interference is one explanation. Less practice on regression is another. A useful control would train on the same 65,536 regression tables alone. That would match exposure to regression at the cost of different total step counts.",
            ),
            ("## 同一层用三次，会怎样？", "## What happens when layers are reused?"),
            (
                "另一项实验让网络的不同深度共用参数。分类和回归仍然分开训练。Tab-Loop 4×3 的回归模型用约 1,140 万参数，未共享的 TabICLv2 用约 2,854 万。两组各跑 4,096 步，参数少约六成的版本在三个面板上回归均值都更高。",
                "A separate experiment reused parameters across depth. Classification and regression still had separate training runs. The Tab-Loop 4×3 regressor used about 11.40M parameters against 28.54M for the unshared TabICLv2 model. At 4,096 steps the version with roughly 60% fewer parameters had higher mean regression scores on all three panels.",
            ),
            "@loop",
            (
                "但在二分类上，Dev48 的平均 AUC 从 0.8018 降到 0.7915，Blind20 却从 0.9031 升到 0.9073。模型文件可以更小，同一层反复计算仍然要花时间。真正关心推理速度的读者，还需要同设备上的计时对照。",
                "For binary classification, however, mean AUC fell from 0.8018 to 0.7915 on Dev48 and rose from 0.9031 to 0.9073 on Blind20. The weights take less space, but applying them repeatedly still costs time. A latency claim would require timings on the same device.",
            ),
        ],
    ),
    dict(
        slug="categorical-columns",
        date="2026-12-13",
        tag=("数据与评测", "Data and evaluation"),
        title=(
            "换合成数据之前，先查一列是怎么读的",
            "Before changing the training data, check how a column is read",
        ),
        lead=(
            "同一个开关让购物数据的预测更准，却让房价预测更差。把所有表取平均，这件事几乎看不出来。",
            "The same switch improved predictions on a shopping dataset and hurt them on a housing dataset. The averages nearly hid both effects.",
        ),
        body=[
            ("## 数字 3 是数量，还是类别？", "## Is 3 a quantity or a category?"),
            (
                "如果 3 代表街区编号，编号相邻的两个街区未必挨在一起。Lattice 的编码器可以接收一份标记，说明哪些列是类别。复查时我们发现，这批从头训练的模型在训练时没有收到标记，评测时却收到了。于是，评测会用到训练时没有学过的类别编码参数。",
                "If 3 identifies a neighborhood, consecutive numbers need not indicate nearby places. The Lattice encoder accepts a mask that marks categorical columns. In our runs from scratch we had omitted this mask in training but supplied it at evaluation. This activated categorical encoding parameters that had received no training.",
            ),
            (
                "我们冻结第 12,288 步的 Lattice FULL，在评测时只关掉传给编码器的类别标记。类别到数字的映射、其他预处理和随机种子保持原样。纯数值表的得分完全没变。Dev48 回归均值只从 0.7092 变到 0.7137。",
                "We froze Lattice FULL at step 12,288 and turned off only the mask passed to the encoder at evaluation. Category IDs, other preprocessing and seeds stayed fixed. Scores on numerical-only tables were unchanged. Mean regression R² on Dev48 moved from 0.7092 to 0.7137.",
            ),
            "@mask",
            ("## 表与表之间的差别更大", "## Looking at individual tables"),
            (
                "Black Friday 和 Ames Housing 都在 Blind30-v2 里。一张提高约 0.044，另一张下降约 0.084。同一面板的平均 R² 却只从 0.7588 变到 0.7580。只看平均数，很容易把评测流程造成的差异算在模型头上。",
                "Black Friday and Ames Housing both belong to Blind30-v2. One gained about 0.044 while the other lost about 0.084. The panel mean barely moved, from 0.7588 to 0.7580. An average alone could easily hide a difference introduced by the evaluation procedure.",
            ),
            ("## 合成表该怎样生成？", "## Which synthetic tables should we generate?"),
            (
                "如果训练中的表过于容易，模型在真实表上就可能低估噪声。要检验这个猜想，我们想固定模型、优化器、表数和类别处理，只改变合成表的生成方式，再分别看噪声强弱不同的表。这次复查还无法回答数据和架构哪一个更重要。",
                "If synthetic tasks are too easy, the model may underestimate noise on real tables. To test that idea we would hold the model, optimizer, table count and categorical handling fixed, vary only the generator and examine performance at different noise levels. The present check leaves the relative importance of data and architecture open.",
            ),
        ],
    ),
    dict(
        slug="before-training",
        date="2026-12-11",
        tag=("V11.3 → V23", "V11.3 → V23"),
        title=("还没训练，模型为什么已经会预测？", "Why can a model predict before training?"),
        lead=(
            "从 V11.3 到 V23，我们把同一个问题反过来问。知道了训练后能得几分，还得知道开始前能得几分。",
            "Between V11.3 and V23 we turned a familiar question around. Once we know the final score, what score did we start from?",
        ),
        body=[
            ("## 先固定权重", "## First, hold the weights fixed"),
            (
                "11 月的 V11.3 实验把同一份权重放到 46 张开发表上，与 XGBoost 逐表比较。单次推理赢 15 张，八次集成赢 22 张，沿用集成输出再调分类温度后赢 24 张。训练没有变，预测方法就能改变胜负。这里的胜场只属于那批表和那套规则。",
                "In November we compared one V11.3 checkpoint with XGBoost on 46 development tables. It won 15 tables with a single prediction, 22 with an eight-member ensemble and 24 after adjusting classification temperature on the same ensemble outputs. The inference procedure alone changed the count. Those wins apply only to that comparison.",
            ),
            (
                "12 月的 V23 让我们从另一端看这个问题。只要给出有答案的参照行，模型即使没做过一次参数更新，也可以利用原始特征寻找相似样本，并在参照行内部轮流留出一行来选预测方法。零步的时候，它就已经用上了当前表的信息。",
                "In December, V23 gave us a way to look from the other end. Given labeled examples, it can use raw features to find similar rows and choose a predictor by leaving out one labeled row at a time. Even before the first weight update, it has information from the current table.",
            ),
            "@zero",
            ("## 训练增加了什么？", "## What did training add?"),
            (
                "在 Blind20 的 8 张回归表上，初始化模型的平均 R² 是 0.7218。第 384 步用指数移动平均权重得到 0.7362，相差 0.0144。Dev48 上最高的已列分数出现在第 128 步。两组都曾反复查看，我们不能取各自最好的那一步来预报新表的成绩。",
                "On the eight regression tables in Blind20, the initialized system averaged 0.7218 in R². The exponential moving average of the weights at step 384 scored 0.7362, a difference of 0.0144. On Dev48 the highest score shown came at step 128. We have inspected both panels repeatedly. Picking the best step for each would give an unreliable estimate on fresh tables.",
            ),
            (
                "零步分数来自初始化模型和整套预测流程。要辨认预训练到底教会了模型什么，可以把参照行、待预测行和最后的预测方法全部固定，分别输入原始特征、随机初始化的表征和训练后的表征。这样才有机会分开当前表提供的线索和从别的表带来的经验。",
                "The starting score belongs to the whole initialized system. To isolate what pretraining taught it, we would keep the labeled rows, test rows and final prediction rule identical, then compare raw features, randomly initialized representations and trained representations. That comparison could separate information in the current table from experience carried over from other tables.",
            ),
        ],
    ),
]
