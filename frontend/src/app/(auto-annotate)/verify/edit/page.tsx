import React, { Suspense } from "react";
import { ManualAnnotatorView } from "@/features/auto-annotate/ManualAnnotatorView";

// Verify → Edit: the full annotator (boxes, polygons, drag, SAM Smart Select,
// AI find, undo/redo) on the same job, saving straight back to the review queue.
export default function VerifyEditPage() {
  return (
    <Suspense
      fallback={
        <div className="p-12 text-center text-sm text-[#A1A1AA]">
          Loading the editor...
        </div>
      }
    >
      <ManualAnnotatorView basePath="/verify/edit" embeddedInVerify />
    </Suspense>
  );
}
