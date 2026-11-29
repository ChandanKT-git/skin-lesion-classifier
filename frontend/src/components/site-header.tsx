"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { ArrowRight, Menu, ScanSearch, X } from "lucide-react";

const links = [
  { label: "Home", href: "#home" },
  { label: "About", href: "#about" },
  { label: "Research", href: "#research" },
  { label: "Model", href: "#model" },
  { label: "Documentation", href: "#documentation" },
];

export function SiteHeader() {
  const [menuOpen, setMenuOpen] = useState(false);
  const pathname = usePathname();

  return (
    <header className="site-header">
      <div className="header-inner page-shell">
        <Link className="brand" href="/" aria-label="DermaAI home" onClick={() => setMenuOpen(false)}>
          <span className="brand-symbol" aria-hidden="true"><ScanSearch size={29} strokeWidth={1.8} /></span>
          <span className="brand-copy">
            <strong>DermaAI</strong>
            <span>Dermoscopy Intelligence</span>
          </span>
        </Link>

        <button
          className="mobile-menu-toggle"
          type="button"
          aria-label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
          aria-expanded={menuOpen}
          onClick={() => setMenuOpen((open) => !open)}
        >
          {menuOpen ? <X size={23} /> : <Menu size={23} />}
        </button>

        <nav className={`main-nav${menuOpen ? " is-open" : ""}`} aria-label="Main navigation">
          {links.map((link, index) => {
            const href = pathname === "/" ? link.href : `/${link.href}`;
            const active = (pathname === "/" && index === 0)
              || (pathname === "/model-card" && link.label === "Model")
              || (pathname === "/documentation" && link.label === "Documentation");
            return (
            <a
              className={active ? "nav-link is-active" : "nav-link"}
              href={href}
              key={link.label}
              onClick={() => setMenuOpen(false)}
            >
              {link.label}
            </a>
            );
          })}
          <Link className="button button-primary header-cta" href="/login">
            Start Analysis <ArrowRight size={18} aria-hidden="true" />
          </Link>
        </nav>
        <Link className="button button-primary header-cta desktop-cta" href="/login">
          Start Analysis <ArrowRight size={18} aria-hidden="true" />
        </Link>
      </div>
    </header>
  );
}
