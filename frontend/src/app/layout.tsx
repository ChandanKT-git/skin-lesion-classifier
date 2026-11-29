import type { Metadata } from "next";
import localFont from "next/font/local";
import "./globals.css";

const montserrat = localFont({
  src: "../../public/montserrat-latin-wght-normal.woff2",
  variable: "--font-montserrat",
  weight: "100 900",
  display: "swap",
  preload: true,
});

export const metadata: Metadata = {
  title: "DermaAI | Dermoscopy Intelligence",
  description:
    "A research platform exploring DINOv2-based classification and triage of dermoscopic skin lesions.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className={`${montserrat.variable} min-h-screen antialiased`}>{children}</body>
    </html>
  );
}
