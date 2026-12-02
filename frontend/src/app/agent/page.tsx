import React, { Suspense } from "react";
import { AgentView } from "@/features/agent/AgentView";

export default function AgentPage() {
  return (
    <Suspense
      fallback={
        <div className="c1-card p-12 text-center text-sm text-[#A1A1AA]">
          Loading the CV-Engineer Agent...
        </div>
      }
    >
      <AgentView />
    </Suspense>
  );
}
