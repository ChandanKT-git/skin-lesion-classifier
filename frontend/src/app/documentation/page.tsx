import Link from "next/link";
import { ArrowLeft, ArrowRight, BookOpen, Database, ShieldCheck } from "lucide-react";
import { SiteHeader } from "@/components/site-header";

export default function DocumentationPage() {
  return (
    <>
      <SiteHeader />
      <main className="document-page page-shell">
        <Link href="/" className="back-link"><ArrowLeft size={17} /> Back to home</Link>
        <div className="document-heading"><span className="section-kicker">Project Documentation</span><h1>Research context and system notes</h1><p>Summaries are based on the documentation and implementation in this repository.</p></div>
        <div className="document-grid">
          <section className="document-panel"><Database size={24} /><h2>Dataset & workflow</h2><p>HAM10000 contains 10,015 dermoscopic images across seven lesion categories and is used by the offline training pipeline. The app loads a trained model bundle for inference; it does not read the training dataset during image analysis.</p><p>The workflow includes image format and quality checks, preprocessing, model scoring, probability calibration, and triage thresholds.</p></section>
          <section className="document-panel"><ShieldCheck size={24} /><h2>Use and limitations</h2><p>This research prototype is not a certified diagnostic device. It must not be used to diagnose, rule out a condition, or delay care. A qualified clinician must review every case.</p><p>HAM10000 representation gaps, class imbalance, prevalence shift, and lack of subgroup evaluation limit how results should be interpreted.</p></section>
          <section className="document-panel document-panel-wide"><BookOpen size={24} /><h2>Continue reading</h2><div className="doc-link-list"><Link href="/model-card"><span><strong>Model card</strong><small>Architecture, intended use, calibration, results, and known biases</small></span><ArrowRight size={18} /></Link><Link href="/#research"><span><strong>Research overview</strong><small>Dataset, model stages, and classification workflow</small></span><ArrowRight size={18} /></Link><Link href="/workspace"><span><strong>Migration status</strong><small>What is connected in the Next.js frontend today</small></span><ArrowRight size={18} /></Link></div></section>
        </div>
      </main>
      <footer className="site-footer page-shell"><span>DermaAI · Dermoscopy Intelligence</span><span>Research use only</span></footer>
    </>
  );
}
