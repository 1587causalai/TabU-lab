# Bilingual prose and inline HTML keep their punctuation and paragraph breaks.
# ruff: noqa: E501, RUF001
"""Build the two editions of the TabU-lab notebook without runtime data requests."""

import json
import sys
from html import escape
from pathlib import Path

from notes import NOTES

PUBLIC = Path(__file__).resolve().parents[1] / "public"
BASE = "https://research.wehub.us/tabu-lab/"
GIT = "https://github.com/1587causalai/TabU-lab"
DATA = json.loads((PUBLIC / "december-2026.json").read_text())
KEYS = ["dev48_reg12", "blind20_reg8", "blind30_reg11"]
PANELS = DATA["panels"]
SAVE = []
OLD = [
    (
        "11-30",
        "zh/blog/tabarena-regression-survey/",
        "TabArena 前 30+ 模型怎样做回归？",
        "How leading TabArena models handle regression · 中文",
    ),
    (
        "11-28",
        "zh/blog/v113-presence-aux-query-ablation/#checkpoint-inference",
        "同一份权重，15 胜、22 胜、24 胜",
        "One checkpoint, 15 wins, 22 wins, 24 wins · 中文",
    ),
    (
        "11-26",
        "zh/blog/v113-presence-aux-query-ablation/",
        "多一个参数，多一行数据，真的值得吗？",
        "Is an extra parameter or an extra row worth it? · 中文",
    ),
    (
        "11-22",
        "blog/v11-classification-residual-retrieval/",
        "向相似样本借残差，为什么反而让分类预测变差？",
        "When residual corrections hurt classification",
    ),
    (
        "10-29",
        "blog/speed-bottleneck-breakthrough-20261029/",
        "训练速度的瓶颈在哪里？",
        "Where did training time go?",
    ),
    (
        "10-29",
        "experiments/research-update-20261029/",
        "相同任务上的预测表现与成本",
        "Prediction and cost on matched tasks",
    ),
    (
        "10-24",
        "blog/october-research-retrospective/",
        "十月研究回顾，从拟合走向迁移",
        "October retrospective on fitting and transfer",
    ),
    (
        "10-20",
        "experiments/v9-reconstruction/",
        "重构误差减半，新观测风险几乎没变",
        "Reconstruction error halved. Risk on new observations barely moved.",
    ),
    ("08-27", "blog/introducing-tabu-lab/", "介绍 TabU-lab", "Introducing TabU-lab"),
]


def table(caption, headers, rows):
    head = "".join(f'<th scope="col">{x}</th>' for x in headers)
    body = "".join(
        '<tr><th scope="row">'
        + str(row[0])
        + "</th>"
        + "".join(f"<td>{x}</td>" for x in row[1:])
        + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><caption>{caption}</caption><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def choice(name, labels):
    return (
        f'<div class="choices" role="group" aria-label="{name}" hidden>'
        + "".join(
            f'<button type="button" aria-pressed="{str(i==0).lower()}">{label}</button>'
            for i, label in enumerate(labels)
        )
        + "</div>"
    )


def dots(t):
    labels = [t("首批", "First batch"), t("复测", "Replication")]
    html = (
        '<figure class="dots" data-switch><div class="fighead"><h3>'
        + t("误报的场景数", "False positives")
        + "</h3>"
        + choice(t("选择样本", "Sample"), labels)
        + "</div>"
    )
    for i, r in enumerate(DATA["unit"]):
        q = r["intercept_only"]
        a = q["transitions"]
        outcomes = [
            pair for pair in ["1_to_1", "1_to_0", "0_to_1", "0_to_0"] for _ in range(a[pair])
        ]
        assert len(outcomes) == 32
        html += f'<div data-view><span class="fallback">{labels[i]}</span>'
        for col, label, k in [
            (0, t("原始预测", "Original"), "before"),
            (-1, t("扣除个人基线后", "After centering"), "after"),
        ]:
            n = q["count_" + k]
            assert sum(int(x[col]) for x in outcomes) == n
            marks = "".join('<i class="lit"></i>' if x[col] == "1" else "<i></i>" for x in outcomes)
            html += f'<div class="sample"><div>{label}<b>{n}<small> / 32</small></b></div><div class="matrix" aria-hidden="true">{marks}</div></div>'
        fixed, new, kept = (a[k] for k in ("1_to_0", "0_to_1", "1_to_1"))
        html += (
            '<p class="transition">'
            + t(
                f"消除 {fixed} 次误报，新增 {new} 次，另有 {kept} 次仍然误报。",
                f"{fixed} corrected, {new} new and {kept} persistent false positives.",
            )
            + "</p></div>"
        )
    return (
        html
        + "<figcaption>"
        + t(
            "每个点代表一个合成场景。橙色表示误报，上下位置对应。",
            "Each dot is a synthetic case. Orange marks a false positive. The same case occupies the same position in both grids.",
        )
        + "</figcaption></figure>"
    )


def curves(t):
    html = (
        '<figure class="curves" data-switch><div class="fighead"><h3>'
        + t("平均 R²", "Mean R²")
        + "</h3>"
        + choice(t("评测面板", "Evaluation panel"), PANELS)
        + "</div>"
    )
    series = DATA["scaling"]
    steps = DATA["steps"]
    html += (
        '<div class="key">'
        + "".join(f'<span class="line{idx}">{k}</span>' for idx, k in enumerate(series))
        + "</div>"
    )
    for i, (name, key) in enumerate(zip(PANELS, KEYS, strict=True)):
        n = DATA["regression_tables"][i]
        values = [r["mean_r2"][key] for r in series.values()]
        lo, hi = [(0.7, 0.725), (0.75, 0.79), (0.71, 0.77)][i]
        xs = [56 + 440 * (s - steps[0]) / (steps[-1] - steps[0]) for s in steps]

        def y(v, lo=lo, hi=hi):
            return 16 + 162 * (hi - v) / (hi - lo)

        html += f'<div data-view><span class="fallback">{name}</span><svg viewBox="0 0 526 218" aria-hidden="true">'
        count = [5, 4, 4][i]
        for j in range(count + 1):
            val = lo + (hi - lo) * j / count
            html += f'<path class="grid" d="M56 {y(val):.2f}h440"/><text x="48" y="{y(val)+5:.2f}" text-anchor="end">{val:.3f}</text>'
        for s, x in zip(steps, xs, strict=True):
            html += f'<text x="{x:.2f}" y="204" text-anchor="middle">{s:,}</text>'
        for idx, v in enumerate(values):
            points = " ".join(f"{x:.2f},{y(r):.2f}" for x, r in zip(xs, v, strict=True))
            html += f'<g class="line{idx}"><polyline points="{points}"/>'
            for x, r in zip(xs, v, strict=True):
                marker = [
                    '<circle r="4"/>',
                    '<path d="M-4 -4h8v8h-8Z"/>',
                    '<path d="M0 -5L5 4H-5Z"/>',
                ][idx]
                html += f'<g transform="translate({x:.2f} {y(r):.2f})">{marker}</g>'
            html += "</g>"
        html += "</svg>"
        html += (
            "<figcaption>"
            + t(
                f"横轴为训练步数。{name} 共 {n} 张回归表。纵轴范围随面板变化。",
                f"Training steps on the horizontal axis. {n} regression tables in {name}. The vertical scale varies by panel.",
            )
            + "</figcaption>"
        )
        rows = [[f"{step:,}", *[f"{v[j]:.4f}" for v in values]] for j, step in enumerate(steps)]
        html += (
            "<details><summary>"
            + t("查看逐步数值", "View checkpoint values")
            + "</summary>"
            + table(name + " · " + t("平均 R²", "Mean R²"), [t("步数", "Step"), *series], rows)
            + "</details></div>"
        )
    return html + "</figure>"


def exhibit(key, t):
    if key == "@dots":
        return dots(t)
    if key == "@curves":
        return curves(t)
    if key == "@zero":
        rows = [
            [
                f"{r[0]} · " + (t("初始化", "Initial") if not r[0] else "EMA"),
                f"{r[2]:.4f}",
                f"{r[3]:.4f}",
            ]
            for r in DATA["v23"]["mean_r2"]
        ]
        return table(
            t(
                "V23 回归平均 R²，按参照行留一法选择读出",
                "V23 mean R² with leave-one-out selection on labeled rows",
            ),
            [t("步数与权重", "Step and weights"), "Dev48", "Blind20"],
            rows,
        )
    if key == "@errors":
        rows = [
            [
                t("首批", "First batch") if i == 0 else t("复测", "Replication"),
                *[f"{d['opposite']['gap_mae_'+side]:.5f}" for side in ("before", "after")],
            ]
            for i, d in enumerate(DATA["unit"])
        ]
        return table(
            t(
                "反向斜率题的响应差平均绝对误差，越低越好",
                "Mean absolute error of the response gap for opposite slopes, lower is better",
            ),
            [t("样本", "Batch"), t("原始预测", "Original"), t("扣除基线后", "Centered")],
            rows,
        )
    if key == "@mask":
        vals = DATA["categorical_mask"]["regressor"]
        return table(
            t("三张含类别列的表，单表 R²", "R² on three tables with categorical columns"),
            [t("表", "Table"), t("标记开启", "Mask on"), t("标记关闭", "Mask off")],
            [
                [k.split("|")[1].replace("_", " ").title(), f"{v[0]:.4f}", f"{v[1]:.4f}"]
                for k, v in vals.items()
            ],
        )
    if key in ("@loop", "@joint"):
        m = DATA["joint_and_sharing"]
        if key == "@joint":
            labels = [t("只做回归", "Regression only"), t("交替训练", "Alternating")]
            a = {k: v[0] for k, v in DATA["scaling"]["TabSil FULL"]["mean_r2"].items()}
            b = m["tabsil_full__joint"]["panels"]
        else:
            labels = ["TabICLv2", "Tab-Loop 4×3"]
            a, b = (m[x + "__reg"]["panels"] for x in ("tabiclv2", "tabloop_4x3"))
        return table(
            t("第 4,096 步的回归平均 R²", "Mean regression R² at step 4,096"),
            [t("面板", "Panel"), *labels],
            [[p, f"{a[k]:.4f}", f"{b[k]:.4f}"] for p, k in zip(PANELS, KEYS, strict=True)],
        )
    raise ValueError(key)


def render(zh, route):
    def t(cn, en):
        return cn if zh else en

    def loc(pair):
        return t(*pair)

    lang = t("zh-CN", "en")
    folder = t("zh/", "") + route
    root = "../" * folder.count("/")
    home = "../" * route.count("/") or "./"

    def link(item):
        return home + "blog/" + item["slug"] + "/"

    def older(path):
        return BASE + ("zh/" if zh and not path.startswith("zh/") else "") + path

    def entry(item, heading="h3"):
        return f"""<li><time datetime="{item['date']}">{item['date']}</time>
        <div><{heading}><a href="{link(item)}">{loc(item['title'])}</a></{heading}>
        <p>{loc(item['lead'])}</p></div><span aria-hidden="true">↗</span></li>"""

    def action(url, txt):
        return f'<a class="action" href="{url}">{txt} <span aria-hidden="true">→</span></a>'

    def resources():
        return f"""<div class="resources" id="ledger">
          <a href="{home}blog/">{t('全部手记','All notes')} ↗</a>
          <a href="{BASE+t('zh/','')}experiments/">{t('实验记录','Experiments')} ↗</a>
          <a href="{root}december-2026.json">{t('本期数据','Issue data')} ↓</a>
          <a href="{BASE}models/">{t('模型目录','Models')} ↗</a>
        </div>"""

    def archive():
        links = ""
        for date, path, cn, en in OLD:
            links += f'<li><time datetime="2026-{date}">2026-{date}</time><a href="{older(path)}">{t(cn,en)}</a></li>\n'
        return '<ul class="earlier">' + links + "</ul>"

    def past():
        atlas = "https://wehub.us/gong/tabular-foundation-models/"
        return f"""<section id="research-timeline" class="chapter">
        <div class="sectionhead"><h2 id="research-timeline-heading">{t('研究档案','Research archive')}</h2>{resources()}</div>
        <div class="past"><div id="v113-ablation"><a href="{older(OLD[1][1])}">{t('同一份权重，15 胜、22 胜、24 胜','One checkpoint, 15 wins, 22 wins, 24 wins · 中文')} ↗</a>
        <p>{t('在同一批 46 张开发表上，对照 XGBoost，逐项改变推理方法。','V11.3 against XGBoost on the same 46 development tables, changing the inference procedure.')}</p></div>
        <div id="v9-study"><a href="{older(OLD[7][1])}">{t('重构误差减半，新观测风险几乎没变','Reconstruction error halved. Risk barely moved.')} ↗</a>
        <p>{t('V9 在旧记录上拟合得更好，预测同一个体的新观测却几乎没有改善。','V9 fit existing observations better, with little improvement on new observations of the same individual.')}</p></div></div>
        <details><summary>{t('2026 年研究历程与复现实验资料','2026 timeline and reproducibility resources')}</summary>
        <ul class="earlier">
        <li><time>05 – 06</time><div><a href="https://research.wehub.us/blog/hcgm/causal-regression/">{t('从因果回归出发','Starting from causal regression')}</a> · <a href="https://arxiv.org/abs/2401.15911">DiscoSCM</a></div></li>
        <li><time>07 – 08</time><div><a href="https://wehub.us/gong/10-paper-portfolio/papers/p11-tabular-foundation-models/technical-articles/model-architecture/">{t('早期 TabUF 设计','Early TabUF designs')}</a> · <a href="https://arxiv.org/abs/2608.25118v1">{t('个体建模预印本','Unit modeling preprint')}</a></div></li>
        <li><time>09</time><div><a href="{GIT}/blob/main/docs/research/tar-shared-fit-20260907/README.md">{t('TAR 共学 120 张合成表','Fitting 120 synthetic tables with TAR')}</a> · <a href="{GIT}/blob/main/docs/tutorials/table-restoration.md">{t('表格恢复教程','Table restoration tutorial')}</a></div></li>
        <li><time>10</time><div><a id="review-20261029" href="{older(OLD[5][1])}">{t('准确率与成本','Accuracy and cost')}</a> · <a id="speed-milestone-20261029" href="{older(OLD[4][1])}">{t('训练速度','Training speed')}</a></div></li>
        <li id="release"><time>11</time><div id="release-heading"><a id="lite-scope" href="{BASE}zh/experiments/#v104-support-8192">{t('V10.4 支撑行数对照','V10.4 support size · 中文')}</a> · <a href="https://github.com/1587causalai/kumo-small-cellridge-1024#readme">{t('权重与复现','Weights and reproduction')}</a> · <a href="https://github.com/autogluon/tabarena/pull/735">{t('提交记录','Submission record')}</a> · <a id="v11-roadmap" href="{GIT}/blob/main/README.md#v11-research-roadmap">{t('V11 原型','V11 prototype')}</a> · <a href="{GIT}/blob/main/experiments/v11.6.0/README.md">V11.6.0 Algorithm A</a></div></li>
        <li><time>12</time><a href="{link(NOTES[4])}">{t('追问训练前的起点','Measuring the starting point')}</a></li>
        </ul></details>
        <p id="field-reading"><a href="https://tabular.wehub.us/#reading">{t('表格基础模型指南','Field guide')}</a> · <a href="{atlas}model-atlas/">{t('模型图谱','Model atlas')}</a> · <a href="{atlas}development-system/">{t('研发体系','Development system')}</a> · <a href="https://research.wehub.us/scan/tfm/">{t('领域雷达周报','Weekly scan')}</a> · <a href="https://muse.ai/s/biao-ge-ji-chu-mo-xing-zhi-shi-shu-niu-bxn72xfffwxkxgp/0CbBgcwqHB7XSyV3l0RBqGeuYp1FJP2Fb_pMO583xQ0">{t('资料精选','Selected reading')}</a></p>
        </section>"""

    def questions():
        src = GIT + "/blob/main/docs/research-questions/README.md"
        return f"""<section id="research-focus" class="chapter">
        <h2 id="research-focus-heading">{t('一行数据能告诉我们多少？','What can a single row tell us?')}</h2>
        <div class="example">
        <div><p>{t('想象一张只记录了三个人的表。B 和 A 的两个特征很接近，B 的结果会不会也接近 4.3？','In this tiny table, B looks a lot like A on both features. Does that mean B’s outcome should be close to 4.3?')}</p>
        <p>{t('两个人可能起点相同，变化规律却相反。我们想让模型既能借用其他行的线索，又能从一个人的多次记录中分辨他自己的规律。','Two people can start in the same place and respond in opposite ways. We want a model that can borrow clues from other rows while recognizing a person’s own pattern across repeated observations.')}</p></div>
        {table(t('示例数据','Illustrative data'),[t('个体','Unit'),t('特征 1','Feature 1'),t('特征 2','Feature 2'),t('结果','Outcome')],[['A','2.1','0.8','4.3'],['B','2.2','0.7','<strong>?</strong>'],['C','5.7','1.8','8.6']])}</div>
        <details id="research-questions"><summary id="research-questions-heading">{t('三条长期研究问题','Three open questions')}</summary>
        <ul class="questions"><li><a href="{src}#表征重构与读出">{t('表征与读出','Representation and prediction')}</a> · {t('给定同一份表征，为每条查询单独修正残差，能超过共享的岭回归吗？','With representations fixed, can per-query residual corrections beat a shared ridge regression?')}</li>
        <li><a href="{src}#训练适应与迁移">{t('训练与迁移','Training and transfer')}</a> · {t('调整任务顺序，回放旧例子，能让模型学会新规律又保住旧知识吗？','Can task order and replay help the model learn new patterns while retaining old ones?')}</li>
        <li><a href="{src}#上下文规模效率与评测">{t('上下文与效率','Context and efficiency')}</a> · {t('给定相同的行数，为每条查询挑选参照行，能比随机选行更准吗？','With a fixed row budget, can choosing examples for each query beat random selection?')}</li></ul>
        <p><a href="https://wehub.us/gong/tabular-foundation-models/model-atlas/encoding-guide/">{t('数值编码示例','Numerical encoding')}</a> · <a href="https://wehub.us/gong/tabular-foundation-models/development-system/evaluation-and-generalization/#generalization">{t('泛化检验','Generalization tests')}</a></p>
        </details></section>"""

    title = t("表格基础模型研究手记", "Tabular foundation model notebook")
    desc = t(
        "我们从头训练 TabU，研究如何借助表中其他行的规律，预测同一个体尚未观测到的结果。",
        "We train TabU from scratch to study how patterns across rows can help predict an unseen outcome for one individual.",
    )
    notebook = t("研究手记", "Research notes")
    if not route:
        content = f"""<section class="feature" id="current">
        <div class="opening"><p class="kicker" id="current-heading">{t('个体响应','Individual responses')} <span>·</span> 2026.12.16</p>
        <h1>{t('起点不同，<br>反应就不同吗？','Different starting points,<br>different responses?')}</h1>
        <p>{t('假设两个人的成绩相差十分，多练一小时都能提高两分。我们用合成数据模拟了这种情形。模型常把起点的差距误当成进步幅度的差距。','Imagine two students starting ten points apart and gaining two points each with practice. In synthetic tests like this, our model often mistook a head start for a difference in how much they improved.')}</p>
        {action(link(NOTES[0]),t('读这次实验','Read the experiment'))}</div>
        {dots(t)}</section>
        <div class="paper">
        <section class="chapter" id="mission"><h2>{t('我们走到了哪里','Where we are')}</h2>
        <p>{desc}</p>
        <p>{t('12 月，我们发现 TabU V23 还没训练，就能利用当前表中已有的答案做预测。在 8 张反复查看过的回归表上，它的平均 R² 从训练前的 0.7218 提高到第 384 步的 0.7362。','In December, we found that TabU V23 could use labeled rows to make predictions even before training. On eight regression tables we had inspected repeatedly, mean R² rose from 0.7218 at initialization to 0.7362 at step 384.')}</p>
        <p>{t('这让我们开始追问，模型从过去的训练中学到了什么，又从眼前这张表里学到了什么？要回答它，得先测清楚','How much comes from previous training, and how much from the table in front of us? We started by measuring ')}<a href="{link(NOTES[4])}">{t('训练前的起点','what the system could already do')}</a>{t('。','.')}</p></section>
        <section class="chapter scale" id="training"><div><p class="kicker">{t('训练规模','Training scale')} <span>·</span> 2026.12.14</p>
        <h2>{loc(NOTES[1]['title'])}</h2><p>{loc(NOTES[1]['lead'])}</p>
        <p class="fine">{t('每张表最多用 512 行作参照，单次推理。三组表均已反复查看，名称中的 Blind 不代表新盲测。','One prediction per query, up to 512 labeled rows. All three panels have been inspected repeatedly, including those named Blind.')}</p>
        {action(link(NOTES[1]),t('读训练记录','Read the training notes'))}</div>{curves(t)}</section>
        <section class="chapter" id="recent"><div class="sectionhead"><h2>{t('近期手记','Recent notes')}</h2>{action(home+'blog/',t('全部手记','All notes'))}</div>
        <ul class="entries">{''.join(entry(item) for item in NOTES[2:])}</ul></section>{questions()}{past()}</div>"""
        kind = "home"
    elif route == "blog/":
        title = notebook
        desc = t(
            "每篇手记从一个问题出发，记录对照、结果和仍然说不准的地方。",
            "Each note starts with a question and follows the evidence, including the results we still cannot explain.",
        )
        kind = "index"
        content = f"""<div class="paper reading"><p class="kicker">TabU-lab · 2026</p><h1>{title}</h1><p class="lead">{desc}</p>
        <ul class="entries">{''.join(entry(item,'h2') for item in NOTES)}</ul>
        <h2>{t('往期文章','Earlier writing')}</h2>{archive()}{resources()}</div>"""
    else:
        item = next(r for r in NOTES if route == "blog/" + r["slug"] + "/")
        title, desc = loc(item["title"]), loc(item["lead"])
        kind = item["slug"]
        content = f"""<article class="paper reading"><a class="back" href="{home}blog/">← {notebook}</a>
        <p class="kicker">{loc(item['tag'])} <span>·</span> {item['date']}</p><h1>{title}</h1><p class="lead">{desc}</p>"""
        for block in item["body"]:
            if isinstance(block, str):
                content += exhibit(block, t)
            else:
                tag = "h2" if block[0].startswith("## ") else "p"
                content += f'\n<{tag}>{loc(block).removeprefix('## ')}</{tag}>'
        if kind == "before-training":
            content += (
                "<p>"
                + action(
                    older(OLD[1][1]), t("回看 V11.3 的逐表对照", "See the V11.3 comparison · 中文")
                )
                + "</p>"
            )
        if kind == "categorical-columns":
            content += (
                "<p>"
                + action(
                    link(NOTES[1]),
                    t(
                        "对照原评测设置下的训练曲线",
                        "Training curves under the original evaluation settings",
                    ),
                )
                + "</p>"
            )
        if kind == "individual-response":
            scope = t(
                "冻结 V15a 第 128 步。无噪声合成数据，两批均由相同机制生成，随机种子分别为 20261208 和 20261209。",
                "Frozen V15a at step 128. Noise-free synthetic data from one generator with seeds 20261208 and 20261209.",
            )
        else:
            scope = t(
                "按表计算 R² 再取均值，越高越好。Dev48、Blind20、Blind30-v2 的回归子集分别有 12、8、11 张表。三个本地面板都已反复查看，不能用来宣称新盲测表现或 TabArena 排名。",
                "Mean R² gives each table equal weight. Higher is better. Dev48, Blind20 and Blind30-v2 have 12, 8 and 11 regression tables respectively. All three local panels have been inspected repeatedly. These results establish neither fresh holdout performance nor a TabArena rank.",
            )
            if kind != "before-training":
                scope += " " + t(
                    "每张表最多 512 行参照，单成员，CPU FP32。",
                    "Up to 512 labeled rows per table, one model member, CPU FP32.",
                )
        nxt = NOTES[(NOTES.index(item) + 1) % len(NOTES)]
        content += f"""<aside><strong>{t('实验范围','Scope')}</strong><p>{scope}</p>
        <a href="{root}december-2026.json">{t('查看汇总数据与原始记录校验值','Summary data and source hashes')} ↓</a></aside>
        <nav class="next">{t('接着读','Read next')}{action(link(nxt),loc(nxt['title']))}</nav></article>"""
    other = root + t("", "zh/") + route
    page_title = escape(title) + " · TabU-lab"
    anchor = home if route else ""
    links = [
        (anchor + "#current", t("近期研究", "Latest")),
        (anchor + "#training", t("训练曲线", "Curves")),
        (home + "blog/", notebook),
        (anchor + "#research-timeline", t("档案", "Archive")),
    ]
    nav = "".join(f'<a href="{u}">{label}</a>' for u, label in links)
    schema = {
        "@context": "https://schema.org",
        "@type": "ResearchProject"
        if not route
        else "CollectionPage"
        if route == "blog/"
        else "Article",
        "name": title,
        "description": desc,
        "url": BASE + folder,
        "inLanguage": lang,
    }
    if not route:
        schema.update(
            codeRepository=GIT,
            parentOrganization={
                "@type": "Organization",
                "name": "WeHub Research",
                "url": "https://research.wehub.us/",
            },
        )
    html = f"""<!doctype html>
<html lang="{lang}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{page_title}</title>
  <meta name="description" content="{escape(desc)}">
  <link rel="canonical" href="{BASE+folder}">
  <link rel="alternate" hreflang="zh-CN" href="{BASE}zh/{route}">
  <link rel="alternate" hreflang="en" href="{BASE+route}">
  <link rel="alternate" hreflang="x-default" href="{BASE+route}">
  <link rel="icon" href="{root}assets/tabu-mark.svg" type="image/svg+xml">
  <meta property="og:title" content="{page_title}">
  <meta property="og:description" content="{escape(desc)}">
  <meta property="og:url" content="{BASE+folder}">
  <meta property="og:type" content="{'website' if kind in ('index','home') else 'article'}">
  <meta property="og:image" content="{BASE}assets/tabu-mark.svg">
  <script type="application/ld+json">{json.dumps(schema,ensure_ascii=False)}</script>
  <link rel="stylesheet" href="/assets/shxy/shxy-backdrop.css?v=7a610caa">
  <script src="/assets/shxy/shxy-backdrop.js?v=aaee31e9" data-mode="dual" data-default="dark" data-switcher="false" data-signature="off" data-video="off"></script>
  <link rel="stylesheet" href="{root}journal.css?v=20261220c">
  <script defer src="{root}journal.js?v=20261220"></script>
</head>
<body data-site-version="tabu-lab-site-v20261220" data-page-revision="tabu-lab-{lang}-{kind}-v20261220" data-shxy-no-sheet data-shxy-layout="editorial" id="top">
  <a class="skip" href="#main">{t('跳到正文','Skip to content')}</a>
  <header class="mast"><nav class="wrap" aria-label="{t('主导航','Main navigation')}">
    <a class="brand" href="{home}"><img src="{root}assets/tabu-mark.svg" alt="" width="36" height="36">TabU-lab</a>
    <span class="subtitle">{t('表格基础模型研究手记','Tabular foundation model notebook')}</span>
    <div class="nav">{nav}</div>
    <a class="language" href="{other}" hreflang="{t('en','zh-CN')}" lang="{t('en','zh-CN')}">{t('EN','中文')}</a>
    <button class="theme" type="button" data-shxy-toggle aria-label="{t('切换主题','Toggle theme')}"><svg viewBox="0 0 24 24" width="19" height="19" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2"/></svg></button>
  </nav></header>
  <main id="main" class="wrap">{content}</main>
  <footer id="support" class="wrap"><div id="join"><span id="lanes">{t('欢迎复现实验、提供算力或提出新问题。','We welcome replications, computing support and new questions.')}</span>
  <a id="protocol" href="{BASE+'zh/support/' if zh else GIT+'/issues/new'}">{t('支持研究','Get involved')} ↗</a></div>
  <div><a href="{GIT}">GitHub</a> · <a href="{root}agent.json">{t('项目数据','Project data')}</a> · {t('龚鹤扬','Heyang Gong')} · <a href="https://research.wehub.us/">WeHub Research</a></div></footer>
</body>
</html>
"""
    target = PUBLIC / folder / "index.html"
    if "--check" in sys.argv:
        if not target.exists() or target.read_text() != html:
            raise SystemExit(f"Stale projection: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html)
    SAVE.append(target)


if __name__ == "__main__":
    for chinese in [False, True]:
        for page in ["", "blog/", *["blog/" + r["slug"] + "/" for r in NOTES]]:
            render(chinese, page)
    print(f"{len(SAVE)} journal pages in two languages")
