import fs from "node:fs/promises";
import path from "node:path";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";

const buildDir = "C:\\Users\\Administrator\\Documents\\Obsidian Vault\\强化学习笔记\\.vla4ad_build";
const outDir = path.join(buildDir, "qa_renders");
await fs.mkdir(outDir, { recursive: true });
const src = path.join(buildDir, "output", "VLA4AD_Slides_中文复刻版.pptx");
const presentation = await PresentationFile.importPptx(await FileBlob.load(src));
for (let i = 1; i <= 17; i += 1) {
  const slide = presentation.slides.getItem(i - 1);
  const blob = await presentation.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(path.join(outDir, `slide-${String(i).padStart(2, "0")}.png`), new Uint8Array(await blob.arrayBuffer()));
}
console.log(outDir);
