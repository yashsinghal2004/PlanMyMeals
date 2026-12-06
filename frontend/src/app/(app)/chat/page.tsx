import type { Metadata } from "next";
import { Suspense } from "react";
import { ChatWindow } from "@/components/chat/chat-window";

export const metadata: Metadata = { title: "Assistant" };

export default function ChatPage() {
  // ChatWindow reads ?c=<conversation id> from the URL, which needs a Suspense boundary.
  return (
    <Suspense fallback={null}>
      <ChatWindow />
    </Suspense>
  );
}
