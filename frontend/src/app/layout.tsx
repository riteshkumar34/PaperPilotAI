import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PaperPilot AI — Multi-Agent Research Assistant",
  description:
    "Stateful LangGraph multi-agent research assistant with hybrid BM25 + vector retrieval, inline page citations, and automated critic fact-checking.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
