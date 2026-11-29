"use client";

import Link from "next/link";
import Image from "next/image";
import { motion, useReducedMotion } from "framer-motion";
import {
  ArrowRight,
  BookOpen,
  ChartNoAxesColumnIncreasing,
  Check,
  Cpu,
  Database,
  FileText,
  FolderOpen,
  Image as ImageIcon,
  Layers3,
  MonitorUp,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import { SiteHeader } from "@/components/site-header";
import { ResearchWorkflow } from "@/components/research-workflow";

const features = [
  { icon: ImageIcon, title: "Upload & Analyze", text: "Process dermoscopic images", href: "/workspace?section=upload" },
  { icon: ChartNoAxesColumnIncreasing, title: "Metrics & Audit", text: "Evaluate model performance", href: "/workspace?section=metrics" },
  { icon: Layers3, title: "Model Card", text: "Model details, calibration, and data", href: "/model-card" },
  { icon: FolderOpen, title: "Case History", text: "Track and review analyzed cases", href: "/workspace?section=history" },
];

const facts = [
  { icon: Database, value: "HAM10000", detail: "Dataset" },
  { icon: Layers3, value: "7", detail: "Lesion Classes" },
  { icon: Cpu, value: "DINOv2", detail: "Backbone" },
  { icon: ShieldCheck, value: "Research Use Only", detail: "Not a certified diagnostic device." },
];

const fadeUp = {
  hidden: { opacity: 0, y: 18 },
  visible: { opacity: 1, y: 0 },
};

export function LandingPage() {
  const reduceMotion = useReducedMotion();
  const initial = reduceMotion ? false : "hidden";

  return (
    <>
      <SiteHeader />
      <main id="home">
        <section className="hero page-shell" aria-labelledby="hero-title">
          <motion.div
            className="hero-copy"
            initial={initial}
            animate="visible"
            variants={fadeUp}
            transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}
          >
            <span className="eyebrow">Research Prototype</span>
            <h1 id="hero-title">AI-Based Analysis of Dermoscopic Skin Lesions</h1>
            <p className="hero-description">
              A research platform for the classification and triage of skin lesions using a DINOv2-based model, trained on the HAM10000 dataset.
            </p>
            <div className="hero-actions">
              <Link className="button button-primary button-large" href="/login">
                <MonitorUp size={21} strokeWidth={1.9} aria-hidden="true" />
                Start Analysis
              </Link>
              <Link className="button button-outline button-large" href="/model-card">
                <BookOpen size={22} strokeWidth={1.9} aria-hidden="true" />
                View Model Card
              </Link>
            </div>
          </motion.div>

          <motion.div
            className="hero-visual"
            initial={reduceMotion ? false : { opacity: 0, scale: 0.975, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.12, ease: [0.22, 1, 0.36, 1] }}
          >
            <div className="lesion-frame">
              <Image src="/dermoscopy-illustration.png" alt="Synthetic dermoscopic-style image made for the landing page; not a patient image" width={1672} height={941} priority sizes="(max-width: 760px) 74vw, 440px" />
              <span className="lesion-corners" aria-hidden="true"><i /><i /><i /><i /></span>
              <div className="image-caption"><span className="caption-dot" /> Illustrative visual · not a patient image</div>
              {!reduceMotion && <div className="scan-line" aria-hidden="true" />}
            </div>
            <div className="prediction-card" aria-label="Illustrative example prediction, not a real patient result">
              <div className="prediction-topline">
                <span>Example Prediction</span>
                <span className="risk-badge"><span aria-hidden="true">!</span> High-Risk</span>
              </div>
              <h2>Melanoma <span>(mel)</span></h2>
              <p className="confidence-label">Confidence (Calibrated) <span className="example-tag">Example only</span></p>
              <div className="confidence-value">54.4%</div>
              <div className="confidence-track" role="img" aria-label="Illustrative confidence level: 54.4 percent">
                <span />
              </div>
            </div>
            <span className="visual-disclaimer">Illustrative interface preview · not a live inference</span>
          </motion.div>
        </section>

        <section className="feature-strip page-shell" aria-label="Workspace features">
          {features.map(({ icon: Icon, title, text, href }) => (
            <Link className="feature-item" href={href} key={title}>
              <span className="feature-icon"><Icon size={41} strokeWidth={1.65} aria-hidden="true" /></span>
              <span className="feature-copy"><strong>{title}</strong><span>{text}</span></span>
              <ArrowRight className="feature-arrow" size={17} aria-hidden="true" />
            </Link>
          ))}
        </section>

        <section className="facts-strip page-shell" aria-label="Project facts">
          {facts.map(({ icon: Icon, value, detail }) => (
            <div className="fact-item" key={value}>
              <Icon size={40} strokeWidth={1.55} aria-hidden="true" />
              <div><strong>{value}</strong><span>{detail}</span></div>
            </div>
          ))}
        </section>

        <section className="content-section page-shell" id="about">
          <div className="section-heading">
            <span className="section-kicker">About DermaAI</span>
            <h2>Researching a clearer path from image to insight.</h2>
          </div>
          <div className="about-grid">
            <p className="section-lead">DermaAI is a research prototype for studying how computer vision can support dermoscopic image classification and clinical triage workflows.</p>
            <div className="about-note"><Stethoscope size={25} /><p>It is designed to support research and clinician review. It does not diagnose, rule out a condition, or replace professional judgment.</p></div>
          </div>
        </section>

        <section className="research-section" id="research">
          <div className="page-shell research-inner">
            <div>
              <span className="section-kicker">Research Overview</span>
              <h2>Built around dermoscopy research.</h2>
              <p>The current workflow uses a trained image model, calibrated probabilities, image quality checks, and explicit triage signals. HAM10000 is used for offline training and evaluation.</p>
              <Link className="text-link" href="/model-card">Explore the model card <ArrowRight size={17} /></Link>
            </div>
            <ol className="workflow-list">
              <li><span>01</span><div><strong>Image quality</strong><p>Validate image format, dimensions, and focus before analysis.</p></div><Check size={18} /></li>
              <li><span>02</span><div><strong>Seven-class model</strong><p>Classify the image across the seven HAM10000 lesion categories.</p></div><Check size={18} /></li>
              <li><span>03</span><div><strong>Calibrated triage</strong><p>Apply calibration, risk thresholds, and inconclusive-case handling.</p></div><Check size={18} /></li>
            </ol>
          </div>
        </section>

        <section className="model-section page-shell" id="model">
          <div className="model-card-preview">
            <div className="model-card-mark"><Cpu size={30} /></div>
            <span className="section-kicker">Model Overview</span>
            <h2>DINOv2 ViT-S/14</h2>
            <p>The documented baseline uses a frozen DINOv2 image encoder with a seven-class linear head. A per-fold temperature scaler calibrates probabilities using inner validation data.</p>
            <div className="model-tags"><span>224 × 224 RGB</span><span>Temperature scaling</span><span>7 classes</span></div>
            <Link className="button button-outline" href="/model-card">Read the model card <ArrowRight size={17} /></Link>
          </div>
          <div className="model-aside">
            <FileText size={27} />
            <h3>Evidence with context</h3>
            <p>Evaluation results are reported as out-of-fold research metrics, with limitations and dataset representation gaps documented alongside them.</p>
            <a className="text-link" href="#documentation">Browse documentation <ArrowRight size={17} /></a>
          </div>
        </section>

        <section className="documentation-section page-shell" id="documentation">
          <div className="documentation-copy">
            <span className="section-kicker">Documentation</span>
            <h2>Read how the research system works.</h2>
            <p>Explore the repository’s existing model, research, and authentication documentation.</p>
          </div>
          <div className="documentation-links">
              <Link href="/model-card" aria-label="Open the model card">
              <BookOpen size={21} /><span><strong>Model card</strong><small>Architecture, evaluation, and limitations</small></span><ArrowRight size={18} />
              </Link>
              <Link href="/documentation" aria-label="Open research documentation">
              <FileText size={21} /><span><strong>Research and calibration</strong><small>Dataset and triage methodology</small></span><ArrowRight size={18} />
              </Link>
          </div>
        </section>

        <section className="disclaimer-band page-shell">
          <ShieldCheck size={29} aria-hidden="true" />
          <div><strong>Research prototype · Not a certified diagnostic device</strong><span>For dermoscopic research use only. Every output requires qualified clinician review.</span></div>
          <Link href="/model-card">Read intended use <ArrowRight size={17} /></Link>
        </section>
        <ResearchWorkflow />
      </main>
      <footer className="site-footer page-shell"><span>DermaAI · Dermoscopy Intelligence</span></footer>
    </>
  );
}
