"use client";

import { motion, useReducedMotion } from "framer-motion";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  CircleHelp,
  Cpu,
  Database,
  FileText,
  Focus,
  Image as ImageIcon,
  Layers3,
  ScanLine,
  SlidersHorizontal,
} from "lucide-react";

const inputs = [
  { icon: ImageIcon, title: "Dermoscopic image", note: "Single lesion image" },
  { icon: Focus, title: "Quality telemetry", note: "Format · dimensions · focus" },
  { icon: SlidersHorizontal, title: "Model bundle", note: "Backbone · calibration · thresholds" },
];

const stages = [
  { icon: ScanLine, title: "Image input & quality gate", note: "Validate, decode, assess focus, strip metadata", tone: "teal" },
  { icon: Cpu, title: "DINOv2 feature extraction", note: "Baseline visual embeddings; model track may vary", tone: "sage" },
  { icon: Layers3, title: "Seven-class scoring & calibration", note: "Classifier head · temperature-scaled probabilities", tone: "amber" },
  { icon: SlidersHorizontal, title: "Triage decision policy", note: "Ranked class; independent risk and inconclusive flags", tone: "charcoal" },
];

const outputs = [
  { icon: BarChart3, title: "Class probabilities", note: "Ranked across seven labels" },
  { icon: CheckCircle2, title: "Calibrated confidence", note: "Temperature-scaled scores" },
  { icon: AlertTriangle, title: "Risk flags", note: "Thresholds apply independently" },
  { icon: CircleHelp, title: "Inconclusive status", note: "Low confidence prompts review" },
];

function FlowParticles({ reduceMotion }: { reduceMotion: boolean }) {
  if (reduceMotion) return null;
  return (
    <g className="workflow-particles">
      <circle r="3"><animateMotion dur="14s" repeatCount="indefinite" path="M212 125 C248 125 264 161 305 184 C356 214 405 146 465 184 S568 213 625 184 S724 145 785 184 S883 216 948 184 C988 164 1002 128 1032 128" /></circle>
      <circle r="2.2" className="particle-sage"><animateMotion dur="17s" begin="-6s" repeatCount="indefinite" path="M212 184 C252 184 268 184 305 184 C360 184 401 211 465 184 S567 146 625 184 S724 215 785 184 S883 149 948 184 C989 204 1005 236 1032 236" /></circle>
      <circle r="2.5" className="particle-amber"><animateMotion dur="19s" begin="-11s" repeatCount="indefinite" path="M212 243 C248 243 264 207 305 184 C356 154 405 222 465 184 S568 155 625 184 S724 223 785 184 S883 152 948 184 C988 204 1002 240 1032 240" /></circle>
      <circle r="2.3" className="orbit-dot orbit-dot-sage"><animateMotion dur="24s" repeatCount="indefinite" path="M465 58 A70 126 0 1 1 464.9 58" /></circle>
      <circle r="2.3" className="orbit-dot orbit-dot-amber"><animateMotion dur="29s" begin="-12s" repeatCount="indefinite" path="M785 58 A70 126 0 1 1 784.9 58" /></circle>
    </g>
  );
}

export function ResearchWorkflow() {
  const reduceMotion = useReducedMotion();

  return (
    <motion.section
      className="workflow-section"
      aria-labelledby="workflow-title"
      initial={false}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.18 }}
      transition={{ duration: 0.65, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="workflow-section-inner page-shell">
        <header className="workflow-heading">
          <h2 id="workflow-title">From Dermoscopic Image to Research Insight</h2>
          <p>Explore how image quality assessment, visual feature extraction, calibrated classification, and triage signals work together.</p>
        </header>

        <div className="workflow-illustration">
          <svg className="workflow-connectors" viewBox="0 0 1200 370" preserveAspectRatio="none" aria-hidden="true">
            <defs>
              <linearGradient id="workflow-line" x1="0" x2="1">
                <stop offset="0" stopColor="#ba946a" stopOpacity=".64" />
                <stop offset=".25" stopColor="#5d9b91" stopOpacity=".8" />
                <stop offset=".52" stopColor="#647d77" stopOpacity=".58" />
                <stop offset=".76" stopColor="#d39a47" stopOpacity=".72" />
                <stop offset="1" stopColor="#ad7954" stopOpacity=".55" />
              </linearGradient>
              <radialGradient id="workflow-halo"><stop stopColor="#83b9ac" stopOpacity=".21" /><stop offset="1" stopColor="#83b9ac" stopOpacity="0" /></radialGradient>
            </defs>
            <g className="workflow-orbit-guides">
              <ellipse cx="465" cy="184" rx="70" ry="126" />
              <ellipse cx="625" cy="184" rx="72" ry="126" />
              <path d="M305 184 C386 38 544 38 625 184 S864 330 948 184" />
              <path d="M305 184 C386 330 544 330 625 184 S864 38 948 184" />
              <circle cx="465" cy="58" r="2.4" /><circle cx="465" cy="310" r="2.4" />
              <circle cx="625" cy="58" r="2.4" /><circle cx="625" cy="310" r="2.4" />
              <circle cx="305" cy="184" r="3" /><circle cx="948" cy="184" r="3" />
            </g>
            <g className="workflow-wires">
              <path d="M212 125 C250 125 264 161 305 184" />
              <path d="M212 184 C250 184 267 184 305 184" />
              <path d="M212 243 C250 243 264 207 305 184" />
              <path d="M305 184 C356 214 405 146 465 184 S568 213 625 184 S724 145 785 184 S883 216 948 184" />
              <path d="M305 184 C356 154 405 222 465 184 S568 155 625 184 S724 223 785 184 S883 152 948 184" />
              <path d="M305 184 C360 184 406 184 465 184 S567 184 625 184 S726 184 785 184 S891 184 948 184" />
              <path d="M948 184 C984 164 1001 118 1032 118" />
              <path d="M948 184 C984 177 1002 163 1032 163" />
              <path d="M948 184 C984 191 1002 205 1032 205" />
              <path d="M948 184 C984 204 1001 250 1032 250" />
            </g>
            <g className="workflow-dust" aria-hidden="true">
              <circle cx="246" cy="115" r="1.3" /><circle cx="265" cy="134" r="1.5" /><circle cx="263" cy="235" r="1.4" />
              <circle cx="1001" cy="132" r="1.5" /><circle cx="1012" cy="146" r="1.2" /><circle cx="1004" cy="226" r="1.4" />
              <circle cx="370" cy="81" r="1.1" /><circle cx="404" cy="300" r="1.3" /><circle cx="710" cy="68" r="1.2" /><circle cx="866" cy="286" r="1.2" />
              <circle cx="273" cy="96" r=".9" /><circle cx="285" cy="111" r="1.1" /><circle cx="988" cy="263" r="1" /><circle cx="974" cy="280" r="1.2" />
            </g>
            <FlowParticles reduceMotion={Boolean(reduceMotion)} />
          </svg>

          <div className="workflow-sources" aria-label="Inference inputs">
            {inputs.map(({ icon: Icon, title, note }, index) => (
              <div className="workflow-source" key={title}>
                <span className={`source-mark source-mark-${index + 1}`}><Icon size={22} strokeWidth={1.65} aria-hidden="true" /></span>
                <span className="workflow-copy"><strong>{title}</strong><small>{note}</small></span>
              </div>
            ))}
          </div>

          <ol className="workflow-pipeline" aria-label="Four stages of image inference">
            {stages.map(({ icon: Icon, title, note, tone }, index) => (
              <li className={`workflow-node tone-${tone}`} key={title} style={{ "--node-delay": `${index * 2}s` } as React.CSSProperties}>
                <span className="workflow-orb"><Icon size={34} strokeWidth={1.55} aria-hidden="true" /></span>
                <span className="workflow-step">0{index + 1}</span>
                <strong>{title}</strong>
                <small>{note}</small>
              </li>
            ))}
          </ol>

          <div className="workflow-outputs" aria-label="Prediction outputs">
            {outputs.map(({ icon: Icon, title, note }, index) => (
              <div className="workflow-output" key={title}>
                <span className={`output-mark output-mark-${index + 1}`}><Icon size={20} strokeWidth={1.7} aria-hidden="true" /></span>
                <span className="workflow-copy"><strong>{title}</strong><small>{note}</small></span>
              </div>
            ))}
          </div>
        </div>

        <div className="workflow-offline" aria-label="Separate offline research evaluation branch">
          <span className="offline-label"><Database size={16} aria-hidden="true" /> Offline research & evaluation</span>
          <span className="offline-step"><Layers3 size={18} aria-hidden="true" /><span><strong>HAM10000</strong><small>Training dataset</small></span></span>
          <span className="offline-flow" aria-hidden="true" />
          <span className="offline-step"><Cpu size={18} aria-hidden="true" /><span><strong>Lesion-grouped folds</strong><small>Cross-validation</small></span></span>
          <span className="offline-flow" aria-hidden="true" />
          <span className="offline-step"><FileText size={18} aria-hidden="true" /><span><strong>OOF reports</strong><small>Metrics · calibration · model card</small></span></span>
          <span className="offline-note">Separate from live inference</span>
        </div>

        <p className="workflow-footnote">The documented baseline uses DINOv2. Other configured model tracks may use a different backbone. Research metrics come from offline, lesion-grouped evaluation.</p>
      </div>

      <svg className="workflow-waves" viewBox="0 0 1600 220" preserveAspectRatio="none" aria-hidden="true">
        <path className="wave wave-teal" d="M-40 132 C170 28 265 193 475 113 S740 44 920 128 1190 204 1370 112 1540 65 1650 120" />
        <path className="wave wave-sand" d="M-50 158 C145 81 286 214 490 150 S770 60 930 147 1195 219 1382 143 1540 104 1650 151" />
        <path className="wave wave-taupe" d="M-50 185 C140 120 285 227 500 178 S750 102 940 177 1195 234 1390 172 1540 138 1650 180" />
      </svg>
    </motion.section>
  );
}
