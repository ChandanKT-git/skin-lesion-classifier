import Link from "next/link";
import { ArrowLeft, ArrowRight, Cpu, FileText } from "lucide-react";
import { SiteHeader } from "@/components/site-header";

export default function ModelCardPage() {
  return (
    <>
      <SiteHeader />
      <main className="document-page page-shell">
        <Link href="/" className="back-link"><ArrowLeft size={17} /> Back to home</Link>
        <div className="document-heading">
          <span className="section-kicker">Model Card · Version 0.1.0</span>
          <h1>Skin Lesion Classifier</h1>
          <p>Architecture, intended use, training data, and calibration from the project’s model card.</p>
        </div>
        <div className="document-grid">
          <section className="document-panel"><Cpu size={24} /><h2>Model details</h2><dl><div><dt>Architecture</dt><dd>Frozen DINOv2 ViT-S/14 image encoder with a seven-class linear head.</dd></div><div><dt>Input</dt><dd>224 × 224 RGB dermoscopic image, bicubic resize and center crop, ImageNet normalization.</dd></div><div><dt>Calibration</dt><dd>Per-fold temperature scaling fitted on inner validation data.</dd></div><div><dt>Evaluation</dt><dd>Five outer folds with StratifiedGroupKFold grouped by lesion ID.</dd></div></dl></section>
          <section className="document-panel"><FileText size={24} /><h2>Intended use & data</h2><dl><div><dt>Purpose</dt><dd>Research into dermoscopy triage support across seven HAM10000 lesion classes.</dd></div><div><dt>Dataset</dt><dd>HAM10000, 10,015 dermoscopic images. Licensed CC BY-NC 4.0.</dd></div><div><dt>Out of scope</dt><dd>Autonomous diagnosis, treatment decisions, non-dermoscopic images, and lesions outside the seven-class label set.</dd></div></dl></section>
        </div>
        <Link className="button button-primary" href="/workspace">Continue to workspace handoff <ArrowRight size={18} /></Link>
      </main>
      <footer className="site-footer page-shell"><span>DermaAI · Dermoscopy Intelligence</span><span>Research use only</span></footer>
    </>
  );
}
