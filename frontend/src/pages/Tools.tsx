import { PageHead } from "../components/common";
import ArchiveVerify from "../components/ArchiveVerify";
import ModelManager from "../components/ModelManager";

/** Archive verification (previously a section of Create archive). */
export function VerifyPage() {
  return (
    <div className="page">
      <PageHead title="Archive verification" />
      <div className="notice">Verification only reads files and compares hashes. It never changes an archive.</div>
      <ArchiveVerify />
    </div>
  );
}

/** AI models (previously only inside Settings). */
export function AiModelsPage() {
  return (
    <div className="page">
      <PageHead title="AI models" />
      <ModelManager />
    </div>
  );
}
