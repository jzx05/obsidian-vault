from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, KeepTogether, PageBreak, Table, TableStyle

OUT = Path(r"C:\Users\Administrator\Desktop\VLA4AD_四人中文演讲稿_约13分钟.pdf")
FONT = r"C:\Windows\Fonts\SourceHanSansSC-Medium.ttf"
pdfmetrics.registerFont(TTFont("SourceHan", FONT))
RED = colors.HexColor("#B82F31")
INK = colors.HexColor("#20242B")
MUTED = colors.HexColor("#56616C")
RULE = colors.HexColor("#DCE1E5")

styles = {
    "title": ParagraphStyle("title", fontName="SourceHan", fontSize=21, leading=31, textColor=INK, spaceAfter=12),
    "deck": ParagraphStyle("deck", fontName="SourceHan", fontSize=10, leading=17, textColor=MUTED, spaceAfter=18),
    "section": ParagraphStyle("section", fontName="SourceHan", fontSize=14, leading=23, textColor=RED, spaceBefore=14, spaceAfter=9),
    "slide": ParagraphStyle("slide", fontName="SourceHan", fontSize=11.5, leading=19, textColor=INK, spaceBefore=12, spaceAfter=5),
    "meta": ParagraphStyle("meta", fontName="SourceHan", fontSize=9, leading=14, textColor=RED, spaceAfter=6),
    "body": ParagraphStyle("body", fontName="SourceHan", fontSize=10, leading=18, textColor=INK, spaceAfter=6),
    "small": ParagraphStyle("small", fontName="SourceHan", fontSize=8.4, leading=14, textColor=MUTED, spaceAfter=7),
}

# Each segment corresponds to one page in the supplied 17-page PDF.
segments = [
    (1, "金增迅", 20, "封面：VLA4AD 综述", "大家好，我们四位今天介绍面向自动驾驶的视觉、语言、动作模型，也就是 VLA4AD。它研究的不只是让车看见道路，还要让车理解指令、说明判断，并最终生成可执行的驾驶动作。我们会沿着技术演进、架构、代表模型、数据评测和未来挑战展开。"),
    (2, "金增迅", 20, "目录与核心问题", "请大家带着一个问题听后面的内容：会描述交通场景的模型，是否就会安全地开车？前半部分我先讲从端到端驾驶到 VLA 的动机与架构；潘晨康讲模型演进，欧州讲数据、训练和评估，最后邓翰林总结挑战与未来方向。"),
    (3, "金增迅", 50, "端到端自动驾驶", "传统自动驾驶一般把检测、预测、规划、控制分开。端到端方法则直接从相机等传感器输入预测轨迹或转向、制动。它减少人工设计的中间模块，也方便把任务目标整体优化；但网络内部为什么做出某个动作不容易审计。更关键的是，训练数据里的平均表现很好，不代表遇到施工改道、突然横穿等长尾情况也可靠。它还缺少自然语言接口，乘客很难问清楚原因，或临时表达一个高层意图。这就是引入语言的动机。"),
    (4, "金增迅", 50, "视觉语言模型进入驾驶", "视觉语言模型把图像编码器和大语言模型连接起来，能回答‘前方为什么减速’、描述行人和信号灯，也可以推断高层的驾驶意图。语言让系统更容易交互，却产生了所谓的动作鸿沟：正确说出‘应该礼让’，并不等于能在两秒内输出平滑且物理可行的制动轨迹。这里还要警惕一种假象：模型回答听上去合理，却可能依赖语言先验而没有真正看清图像。DriveBench 的可靠性研究就专门测试了视觉缺失或受干扰时的这种问题。[R4]"),
    (5, "金增迅", 55, "视觉语言动作统一模型", "VLA 更进一步：多模态编码器提取交通状态，语言模块处理指令与推理，动作头产生轨迹或低层控制。比如用户说‘在安全的路口右转’，系统不能只解释交通规则，还必须把红灯、行人、路权与车辆动力学统一到下一段轨迹中。它有机会打通感知、解释和行动，也让决策更可追问。不过文字解释不自动等于真实的因果依据；解释必须与实际动作一致，并接受闭环验证。另一个现实门槛是同时带有视觉、语言和动作标签的高质量数据稀缺。"),
    (6, "金增迅", 50, "输入输出范式", "看这页的左右两列。输入不仅是相机画面，还可以有激光雷达、毫米波雷达、车辆自身状态，以及‘在下一路口靠右’这样的语言命令。它们的时间同步和坐标对齐很重要：若图像看到的车辆和雷达测到的速度没有对齐，推理再强也会建立在错误状态上。输出可以是直接转向油门、未来若干路径点，或者伴随动作的文字理由。工业系统往往更倾向先预测轨迹，再交给约束和控制器执行，因为轨迹较容易检查碰撞风险与动力学可行性。接下来请潘晨康说明内部模块和模型演进。"),
    (7, "潘晨康", 50, "核心架构模块", "从架构图看，视觉端用 DINOv2、CLIP 等骨干抽取特征，BEV 也就是鸟瞰表示，有助于把多相机信息放进统一的空间坐标。语言端通常在现有大模型上做任务微调，LoRA 等方法降低调整参数的成本。动作端可以自回归地逐个生成动作 token，或用扩散模型生成轨迹；高层计划还可交由 PID、MPC 等控制器执行。这里的关键接口不是把三个模块简单串联，而是让语义中的‘让行’和数值空间里的速度、位置约束一致。"),
    (8, "潘晨康", 50, "四阶段技术演进", "这张图把发展划成四步。第一步，VLM 只在驾驶行为之后给出解释；第二步，语言成为规划中的中间表示；第三步，模型从多模态输入直接生成驾驶动作；第四步，推理和工具使用被放进决策回路。阶段越靠后，语言越接近真正影响动作的机制，但计算成本、错误传播和安全验证也更复杂。我们不能把这四步理解成单向替代：在需要可审计规则的场景，模块化方案可能仍有价值。"),
    (9, "潘晨康", 50, "解释型与模块化模型", "DriveGPT4 展示了用语言解释场景和驾驶行为的可能性，但若语言只是事后描述，就难以证明它参与了决策。CoVLA-Agent 把视觉、语言、动作数据联系得更紧；SafeAuto 则加入交通规则的逻辑表达，尝试检查预测动作是否符合安全知识。[R1] 模块化的好处是每步有清晰接口，也能插入规则校验；代价是多次调用增加延迟，前面模块一旦误判，错误会传给后面的规划模块。我们要区分‘解释可读’与‘控制可靠’这两条评价轴。"),
    (10, "潘晨康", 55, "端到端与推理增强模型", "EMMA 代表更统一的端到端多模态建模；ORION 把历史上下文、语言推理和生成式规划衔接起来，试图缩小语义推理与连续轨迹之间的差距。[R2] AutoVLA 又把连续轨迹离散化为可生成的动作，并设计快思考、慢思考两种模式：简单场景少推理，复杂场景增加推理，再用强化学习微调平衡规划与计算。[R3] 这不是说思维链越长就越安全。问题在于何时值得慢下来思考，以及推理结果是否真的改变正确的行动。下面请欧州接着看数据和评测。"),
    (11, "欧州", 40, "主流模型对比表", "这张表不必逐行读，我们抓三列：输入是单目、多目还是带车辆状态；输出是低层控制、轨迹还是多任务；训练来源是真实道路还是仿真。不同模型在传感器、输出定义和测试基准上并不相同，所以不能直接把两个数字排个名次就判断谁更安全。表中从 DriveGPT4 到 AutoVLA，也反映出研究重点逐渐从可解释性，转向推理和实际动作的耦合。"),
    (12, "欧州", 50, "数据集与基准", "数据至少要覆盖三个维度。nuScenes 一类数据提供真实的多传感器场景；BDD-X 等带有人类驾驶解释；Reason2Drive、DriveLM 则更强调语言推理和问答。长尾测试还需要 Bench2Drive 等基准，把行人突然出现、路口交互、异常天气单独拿出来。这里有一个数据科学问题：人类解释通常在驾驶后标注，未必是司机当时的真实决策依据。若直接把解释当作因果标签，模型可能学会好听的理由，而不是正确的控制策略。"),
    (13, "欧州", 50, "训练流程", "训练一般分三层：先用大规模图文资料建立视觉与语言能力，再用图像、指令、轨迹等三模态驾驶数据进行监督微调或模仿学习，最后针对困难交互与边界情况做强化学习优化。模仿学习的局限是分布偏移：模型稍微偏离专家轨迹后，会遇到训练集中少见的状态。强化学习可以在仿真闭环里探索修正，但奖励函数必须处理碰撞、舒适性、效率的权衡，且仿真中的成功还需面对现实域差。AutoVLA 的强化微调就是这一方向的实例。[R3]"),
    (14, "欧州", 50, "评估指标与可靠性", "评测要分开看三件事：车开得怎样，语言解释是否忠实，遇到干扰还能否稳定。闭环成功率、交通违规和延迟直接关系驾驶行为；BLEU、CIDEr 只能衡量文字相似度，不足以证明解释忠实。DriveBench 在干净、视觉受损、甚至仅有文字线索的条件下比较模型，发现有些合理答案并不真正依赖视觉证据。[R4] 因此评测最好加入视觉依据、动作一致性、分布外天气与传感器噪声，并记录失败类型。下面交给邓翰林收束。"),
    (15, "邓翰林", 65, "开放挑战与未来方向", "左边是三类瓶颈。第一，鲁棒性：语言模型可能幻觉，传感器也会受雨雾遮挡，错误解释如果进入控制回路会放大风险。第二，实时性：幻灯片提出至少 30 赫兹的目标，相当于约 33 毫秒要产生一次输出；实际系统还要给感知、规划和控制分配预算，因此不能只看模型单次推理速度。第三，三模态数据昂贵且长尾稀少。右边的方向是多传感器基础模型、神经网络与可验证规则结合，以及车队级持续学习。但车辆共享经验还必须考虑隐私、数据质量和错误知识传播。安全内核能够检查约束，却也取决于规则覆盖是否完整。"),
    (16, "邓翰林", 60, "结论与批判性总结", "最后我想用三个判断概括：第一，VLA4AD 的真正变化，是让语言从事后说明逐步进入动作生成；第二，丰富数据和统一评估比单独追求更大的模型同样重要；第三，最难的问题不是生成流畅解释，而是让它与正确、及时、可验证的动作一致。原稿把四阶段作为研究脉络，但并不意味着端到端一定优于模块化。ORION、AutoVLA 等论文展示的是特定基准上的进展，[R2][R3] 尚不能推出所有真实道路情形都安全。未来更值得关注的是闭环压力测试、可行轨迹约束与必要时的人类接管。"),
    (17, "邓翰林", 15, "致谢与提问", "我们的介绍到这里。感谢大家聆听。最后留一个问题供讨论：如果模型给出的解释很合理，但实际刹车时机不对，应该用什么指标最早发现这种不一致？欢迎提问。"),
]

assert len(segments) == 17 and sum(s[2] for s in segments) == 780

class SpeechDoc(BaseDocTemplate):
    def __init__(self, filename):
        super().__init__(str(filename), pagesize=A4, leftMargin=53, rightMargin=53,
                         topMargin=55, bottomMargin=55, title="VLA4AD 四人中文演讲稿",
                         author="金增迅、潘晨康、欧州、邓翰林")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height,
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates(PageTemplate(id="normal", frames=frame, onPage=self.decorate))

    def decorate(self, canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setStrokeColor(RULE)
        canvas.line(53, h - 43, w - 53, h - 43)
        canvas.setFont("SourceHan", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(53, h - 34, "VLA4AD  |  中文演讲稿")
        canvas.drawRightString(w - 53, 35, f"第 {doc.page} 页")
        canvas.restoreState()

story = [
    Paragraph("VLA4AD：从理解场景到安全行动", styles["title"]),
    Paragraph("17 页幻灯片逐页演讲稿  /  4 人分工  /  预计 13 分钟", styles["deck"]),
]

rows = [["讲者", "幻灯片", "建议时长", "内容"]]
for name, pages, dur, topic in [
    ("金增迅", "1-6", "4分05秒", "背景、三种范式与输入输出"),
    ("潘晨康", "7-10", "3分25秒", "架构、四阶段与代表模型"),
    ("欧州", "11-14", "3分10秒", "模型对比、数据、训练与评测"),
    ("邓翰林", "15-17", "2分20秒", "挑战、结论与致谢"),
]: rows.append([name, pages, dur, topic])
table = Table(rows, colWidths=[72, 62, 83, 270], hAlign="LEFT")
table.setStyle(TableStyle([
    ("FONTNAME", (0,0), (-1,-1), "SourceHan"), ("FONTSIZE", (0,0), (-1,-1), 9),
    ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("BACKGROUND", (0,0), (-1,0), RED),
    ("TEXTCOLOR", (0,1), (-1,-1), INK), ("LINEBELOW", (0,1), (-1,-1), .5, RULE),
    ("TOPPADDING", (0,0), (-1,-1), 8), ("BOTTOMPADDING", (0,0), (-1,-1), 8),
]))
story += [table, Spacer(1, 11), Paragraph("计时为正常中文语速下的排练目标，包含翻页与交接；引用标记仅供备稿，无需口头读出。", styles["small"])]

previous = None
for number, speaker, seconds, title, body in segments:
    if speaker != previous:
        story.append(Paragraph(f"{speaker}  ·  幻灯片 {number} 开始", styles["section"]))
        previous = speaker
    block = [
        Paragraph(f"第 {number} 页  {title}", styles["slide"]),
        Paragraph(f"讲者：{speaker}  |  建议用时：{seconds} 秒", styles["meta"]),
        Paragraph(body, styles["body"]),
    ]
    story.append(KeepTogether(block))

story.append(PageBreak())
story.append(Paragraph("资料依据与使用边界", styles["section"]))
refs = [
    "[S] 用户提供的《VLA4AD_Slides.pdf》，17 页。逐页标题、模型分类和图表顺序均以此为准；其中 PDF 元数据标题与封面主题不一致，本稿按封面与正文的 VLA4AD 主题写作。",
    "[R1] Zhang 等，SafeAuto: Knowledge-Enhanced Safe Autonomous Driving with Multimodal Foundation Models，arXiv:2503.00211，2025（预印本）。https://arxiv.org/abs/2503.00211",
    "[R2] Fu 等，ORION: A Holistic End-to-End Autonomous Driving Framework by Vision-Language Instructed Action Generation，arXiv:2503.19755，2025（预印本）。https://arxiv.org/abs/2503.19755",
    "[R3] Zhou 等，AutoVLA: A Vision-Language-Action Model for End-to-End Autonomous Driving with Adaptive Reasoning and Reinforcement Fine-Tuning，arXiv:2506.13757，2025（预印本）。https://arxiv.org/abs/2506.13757",
    "[R4] Xie 等，Are VLMs Ready for Autonomous Driving? An Empirical Study from the Reliability, Data, and Metric Perspectives，arXiv:2501.04003，2025（预印本）。https://arxiv.org/abs/2501.04003",
]
for ref in refs:
    story.append(Paragraph(ref, styles["small"]))
story.append(Paragraph("口头排练：每位讲者按页计时。若总时长超过 13 分钟，优先删去第 11 页的模型表概述和第 17 页的讨论问题，不要省略第 14-16 页的评测与安全边界。", styles["small"]))

SpeechDoc(OUT).build(story)
print(OUT)
