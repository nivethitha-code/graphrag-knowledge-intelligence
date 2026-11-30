import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import AccessGate from "@/components/AccessGate";
import Nav from "@/components/Nav";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "GraphRAG Knowledge Intelligence",
  description: "Vector search + knowledge graphs for answering questions across documents",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="h-full flex flex-col font-sans">
        <Nav />
        <main className="flex-1 min-h-0">{children}</main>
        <AccessGate />
      </body>
    </html>
  );
}
