import type { Metadata } from "next";
import { Geist } from "next/font/google";
import Nav from "@/components/Nav";
import { today } from "@/lib/data";
import { formatDate } from "@/lib/format";
import "./globals.css";

const font = Geist({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Macro Risk Monitor",
  description: "How unusual energy market conditions are today compared with the past",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={font.className}>
      <body>
        <header>
          <h1>Macro Risk Monitor</h1>
          <Nav />
          <span>Close on {formatDate(today.date)}</span>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
