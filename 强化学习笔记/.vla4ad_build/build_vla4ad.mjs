import fs from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const workspaceDir = "C:\\Users\\Administrator\\Documents\\Obsidian Vault\\强化学习笔记";
const buildDir = path.join(workspaceDir, ".vla4ad_build");
const pagesDir = path.join(buildDir, "pdf_pages");
const stagingDir = path.join(buildDir, ".codex-finalizer");
const outputDir = path.join(buildDir, "output");
const candidatePath = path.join(stagingDir, "candidate.pptx");
const finalPath = path.join(outputDir, "VLA4AD_Slides_中文复刻版.pptx");
const SKILL_DIR = "C:\\Users\\Administrator\\.codex\\plugins\\cache\\openai-primary-runtime\\presentations\\26.909.12148\\skills\\presentations";
const { resolvePresentationFont, finalizePresentation } = await import(
  pathToFileURL(path.join(SKILL_DIR, "container_tools/artifact_tool_utils.mjs")).href,
);

await fs.mkdir(stagingDir, { recursive: true });
await fs.mkdir(outputDir, { recursive: true });

const family = "Microsoft YaHei";
const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });

const slides = [
  {
    title: "面向自动驾驶的视觉-语言-动作模型综述",
    summary: "综述主题：VLA 模型如何把视觉感知、语言理解与驾驶控制统一起来。",
    notes: "标题：面向自动驾驶的视觉-语言-动作模型综述。\n作者：Sicong Jiang、Zilin Huang、Kangan Qian、Ziang Luo、Tianze Zhu、Yihong Tang、Menglin Kong 等。\n单位：McGill University、清华大学、小米、威斯康星大学麦迪逊分校、明尼苏达大学双城分校。\n说明：带星号的作者为共同贡献者。",
  },
  {
    title: "目录",
    summary: "内容分为七部分：问题背景、VLA4AD 架构、模型进展、数据集与基准、训练评估、挑战与未来方向、结论。",
    notes: "目录：1. 从端到端自动驾驶走向 VLA4AD；2. VLA4AD 架构；3. VLA4AD 模型进展；4. 数据集与基准；5. 训练与评估；6. 挑战与未来方向；7. 结论。",
  },
  {
    title: "从端到端自动驾驶走向 VLA4AD",
    summary: "端到端模型简化了流水线，但黑盒、长尾脆弱且缺少自然语言接口。",
    notes: "端到端自动驾驶：一个神经网络把原始传感器直接映射为转向和制动，移除了手工设计的感知与规划模块。优点是流水线更简单、可进行整体优化。缺点是黑盒难审计、面对长尾事件较脆弱，而且没有自然语言接口，因此难以解释决策或遵循用户指令。",
  },
  {
    title: "视觉-语言模型：从解释走向交互",
    summary: "VLM 融合视觉编码器与大语言模型，能描述场景并回答问题，但仍存在动作鸿沟。",
    notes: "视觉-语言自动驾驶模型：融合视觉编码器与大语言模型，用于场景描述、问答和高层机动决策。优点是能零样本处理罕见目标，并提供人类可读的解释。局限包括动作鸿沟、推理延迟、空间感知不足以及语言模型幻觉风险。这是迈向可交互、可解释驾驶系统的第一步。",
  },
  {
    title: "VLA4AD：把视觉、语言与动作统一起来",
    summary: "统一策略把多模态输入直接连接到轨迹/控制输出，并同时给出文字理由。",
    notes: "视觉-语言-动作自动驾驶模型：由多模态编码器、语言 token 和动作头组成统一策略。输出包括驾驶轨迹或控制信号，以及配套的文字理由。优势是统一视觉-语言-动作系统，支持自由形式的指令跟随与思维链推理，并改善对角落场景的鲁棒性。开放问题包括运行时延迟和三模态数据稀缺。",
  },
  {
    title: "VLA4AD 架构：输入与输出范式",
    summary: "输入包含相机、LiDAR/雷达和语言指令；输出覆盖低层控制、未来轨迹与决策解释。",
    notes: "多模态输入：视觉相机用于捕捉动态场景；LiDAR 与雷达提供精确的三维结构和速度；语言命令与问答定义高层用户意图。输出：低层控制动作，包括直接转向和油门信号；轨迹规划，即未来路点序列；以及与动作结合的解释，为决策提供理由。",
  },
  {
    title: "VLA4AD 架构：核心模块",
    summary: "视觉编码器负责特征提取与 BEV/LiDAR 融合，语言处理器负责任务理解，动作解码器生成轨迹与控制。",
    notes: "视觉编码器：常用自监督骨干包括 DINOv2 与 CLIP，也会进行 BEV 投影和 LiDAR 融合。语言处理器：使用经过任务微调的 LLaMA、Qwen、Vicuna、GPT 等大语言模型，并通过 LoRA 等模型优化方法降低计算开销。动作解码器：采用自回归 token 或扩散式规划器，并以分层控制器把高层决策连接到 PID/MPC。",
  },
  {
    title: "VLA4AD 模型进展：四个关键阶段",
    summary: "研究路径从被动解释器发展到模块化 VLA、端到端 VLA，再到具备推理能力的 VLA 智能体。",
    notes: "四个阶段：1. VLM 作为驾驶解释器，只输出场景描述和问答；2. 模块化 VLA，把语言作为中间表示并连接动作头；3. 端到端 VLA，直接从多模态输入生成动作；4. 增强推理的 VLA，引入推理模型和工具使用智能体，在行动前进行更长期的推理。整体趋势是从被动解释走向主动推理。",
  },
  {
    title: "代表性模型：从解释器到模块化 VLA",
    summary: "DriveGPT4 代表解释型模型；CoVLA-Agent 与 SafeAuto 让语言进入规划闭环，但多阶段结构会带来延迟和级联故障。",
    notes: "代表性模型：DriveGPT4 属于 Pre-VLA，冻结的语言模型在事后描述场景或机动意图，语言只是被动叠加，容易产生语义鸿沟和幻觉。CoVLA-Agent、SafeAuto 属于模块化 VLA，语言成为规划中的主动中间表示，并常用符号规则进行校验。局限是多阶段流水线会增加延迟，并可能在模块边界发生级联故障。",
  },
  {
    title: "代表性模型：端到端 VLA 与推理增强 VLA",
    summary: "EMMA 走向统一端到端网络；ORION、AutoVLA 把长期推理和自适应思维链放进控制回路。",
    notes: "端到端 VLA（如 EMMA）：单一统一网络把多模态传感器输入直接映射为控制动作或轨迹，反应速度快，但在长时域推理和复杂多步规划上仍有困难。推理增强 VLA（如 ORION、AutoVLA）：让语言模型成为控制回路的中心，在行动前进行长期记忆与思维链推理，显示出较好的长期推理和交互潜力，但推理延迟可能成为问题。",
  },
  {
    title: "主流 VLA4AD 模型结构",
    summary: "表格对比 2023–2025 年代表模型的传感器输入、数据集、视觉/语言骨干、输出类型与研究重点。",
    notes: "表 1 汇总 2023–2025 年的 VLA4AD 模型。传感器输入：Single 表示单个前视摄像头，Multi 表示多视角摄像头，State 表示车辆状态及其他传感器输入。输出：LLC 表示低层控制，Traj. 表示未来轨迹，Multi. 表示感知、预测或规划等多任务输出。表中模型包括 DriveGPT-4、ADriver-I、RAG-Driver、EMMA、CoVLA-Agent、OpenDriveVLA、ORION、DriveMoE、VaVIM、DiffVLA、LangCoop、SimLingo、SafeAuto、Impromptu-VLA 和 AutoVLA。",
  },
  {
    title: "数据集与基准",
    summary: "高质量、多样化的数据集是 VLA 研究的基础，覆盖真实世界多传感器数据、长尾安全场景与细粒度推理标注。",
    notes: "大型真实世界数据（如 nuScenes、BDD-X）提供丰富的多传感器信息与人类驾驶解释。关键场景和安全测试（如 Impromptu VLA、Bench2Drive）聚焦长尾和边界情况，这些情况对安全至关重要。细粒度推理数据（如 Reason2Drive、DriveLM）提供结构化语言标注，用于训练模型的复杂推理能力。",
  },
  {
    title: "训练与评估：训练范式",
    summary: "训练通常经历预训练、三模态监督微调，再用强化学习针对角落场景进行优化。",
    notes: "训练范式：1. 预训练，在图像-文本语料上训练视觉与语言骨干；2. 微调，使用图像、文本和控制信号进行三模态模仿学习或监督微调；3. 增强，在角落场景上进行强化学习微调。",
  },
  {
    title: "训练与评估：评价指标",
    summary: "驾驶指标关注闭环成功率、违规与延迟；语言指标关注描述质量和思维链一致性；压力测试覆盖噪声、对抗提示与分布外天气。",
    notes: "驾驶指标：闭环成功率、违规次数和推理延迟。语言指标：BLEU/CIDEr（NuInteract）以及思维链一致性（Reason2Drive）。鲁棒性压力因素：传感器噪声、对抗性提示和分布外天气（DriveBench）。",
  },
  {
    title: "挑战与未来方向",
    summary: "核心挑战是可靠性、实时性和三模态数据瓶颈；未来方向包括基础驾驶模型、神经符号安全与车队级持续学习。",
    notes: "开放挑战：鲁棒性与可靠性，如何抑制语言模型幻觉并在传感器损坏和语言噪声下保持稳定；实时性能，如何让十亿参数模型在车载硬件上达到至少 30 Hz，可采用量化、蒸馏和 MoE；数据瓶颈，高质量、大规模视觉-语言-动作数据仍然稀缺。未来方向：自监督、多传感器基础驾驶模型；结合神经灵活性与可验证逻辑安全内核的神经符号安全；车辆共享新风险知识的车队级持续学习。",
  },
  {
    title: "结论：VLA4AD 综述要点",
    summary: "VLA4AD 正在闭合感知-语言-动作回路，但仍需解决 30 Hz 实时性、形式化安全验证、长尾泛化与角落场景鲁棒性。",
    notes: "综述覆盖：这是首个从输入、核心架构和输出组织 VLA4AD 领域的综合综述。自动驾驶范式经历了从经典端到端流水线到集成式 VLA 系统的转变。VLA4AD 可分为四个阶段：Pre-VLA 解释器、模块化 VLA4AD、端到端 VLA4AD、推理增强 VLA4AD，每一步都进一步闭合感知-语言-动作回路。数据基础依赖多传感器、语言驱动的数据集与基准。关键障碍包括低于 30 Hz 的运行时、形式化安全验证、长尾泛化与角落场景鲁棒性。下一步需要统一评测套件、可扩展记忆与因果推理，以及车队级持续学习。",
  },
  {
    title: "感谢聆听",
    summary: "感谢关注 VLA4AD 研究。联系方式与 Survey GitHub Repo 保留在原稿中。",
    notes: "感谢聆听。联系人：sicong.jiang@mail.mcgill.ca；lijun.sun@mcgill.ca。右下角保留原稿中的 Survey GitHub Repo 二维码。",
  },
];

function addTextBox(slide, { left, top, width, height, text, fontSize, color = "#111111", bold = false, italic = false, align = "left", fill = "none", line = { fill: "none", width: 0 }, insets = { top: 2, right: 6, bottom: 2, left: 6 } }) {
  const box = slide.shapes.add({ geometry: "textbox", position: { left, top, width, height }, fill, line });
  box.text = text;
  box.text.style = { typeface: family, fontSize, color, bold, italic, alignment: align, verticalAlignment: "middle", autoFit: "shrinkText", wrap: "square", insets };
  return box;
}

function addOverlay(slide, index, meta) {
  if (index === 0) {
    addTextBox(slide, { left: 76, top: 242, width: 1080, height: 48, text: meta.title, fontSize: 28, color: "#D64937", bold: true, align: "left" });
    addTextBox(slide, { left: 76, top: 565, width: 1120, height: 48, text: "中文复刻版｜视觉-语言-动作模型与自动驾驶", fontSize: 17, color: "#555555", align: "left" });
    return;
  }
  if (index === slides.length - 1) {
    addTextBox(slide, { left: 380, top: 310, width: 520, height: 58, text: meta.title, fontSize: 34, color: "#D64937", bold: true, align: "center" });
    addTextBox(slide, { left: 360, top: 560, width: 570, height: 38, text: "感谢聆听｜中文复刻版", fontSize: 18, color: "#555555", align: "center" });
    return;
  }
  const header = slide.shapes.add({ geometry: "rect", position: { left: 42, top: 88, width: 1110, height: 52 }, fill: "white/90", line: { fill: "none", width: 0 } });
  addTextBox(slide, { left: 54, top: 92, width: 1085, height: 44, text: meta.title, fontSize: index === 1 ? 25 : 22, color: "#D64937", bold: true, align: "left", insets: { top: 0, right: 4, bottom: 0, left: 4 } });
  const footer = slide.shapes.add({ geometry: "roundRect", position: { left: 44, top: 650, width: 1110, height: 50 }, fill: "white/88", line: { fill: "#D64937/35", width: 1 } });
  addTextBox(slide, { left: 58, top: 653, width: 1080, height: 44, text: `中文要点：${meta.summary}`, fontSize: 14, color: "#333333", align: "left", insets: { top: 0, right: 4, bottom: 0, left: 4 } });
}

for (let i = 0; i < slides.length; i += 1) {
  const slide = presentation.slides.add();
  slide.background.fill = "#FFFFFF";
  const imagePath = path.join(pagesDir, `slide-${String(i + 1).padStart(2, "0")}.png`);
  const imageBytes = new Uint8Array(await fs.readFile(imagePath));
  slide.images.add({ blob: imageBytes, contentType: "image/png", alt: `原始 PDF 第 ${i + 1} 页`, fit: "cover", position: { left: 0, top: 0, width: 1280, height: 720 } });
  addOverlay(slide, i, slides[i]);
  slide.speakerNotes.textFrame.setText(slides[i].notes);
}

await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const requirements = {
  explicitTotalSlideCount: slides.length,
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [],
};
const result = await finalizePresentation({
  ...requirements,
  workspaceDir,
  candidatePath,
  finalPath,
  pythonExecutable: "C:\\Users\\Administrator\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe",
  integrityValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-heading-fit"],
  requiredNativeTableOwnerSlides: [],
  fontPolicy: { basis: "design", families: [family], scriptFonts: { ea: family } },
  verifyArtifactToolImport: true,
  receiptPath: path.join(stagingDir, "VLA4AD_Slides_中文复刻版.validation.json"),
});
if (!result || result.error) throw new Error(`Finalization failed: ${JSON.stringify(result)}`);

await fs.copyFile(finalPath, "C:\\Users\\Administrator\\Desktop\\VLA4AD_Slides_中文复刻版.pptx");
console.log(JSON.stringify({ candidatePath, finalPath, copiedTo: "C:\\Users\\Administrator\\Desktop\\VLA4AD_Slides_中文复刻版.pptx" }));
