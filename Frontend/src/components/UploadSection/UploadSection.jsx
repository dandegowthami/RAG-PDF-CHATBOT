import {
  useState,
  useEffect
} from "react";

import API from "../../services/api";

import "./UploadSection.css";

function UploadSection() {
  const [files, setFiles] = useState([]);
  const [message, setMessage] = useState("");
  const [documents, setDocuments] = useState([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isClearing, setIsClearing] = useState(false);

  const fetchDocuments = async () => {
    try {
      const response = await API.get("/documents");
      setDocuments(parseDocuments(response.data));
    } catch (error) {
      setMessage(getErrorMessage(error, "Unable to load documents."));
    }
  };

  useEffect(() => {
    let active = true;
    const loadDocuments = async () => {
      try {
        const response = await API.get("/documents");
        if (active) {
          setDocuments(parseDocuments(response.data));
        }
      } catch (error) {
        if (active) {
          setMessage(getErrorMessage(error, "Unable to load documents."));
        }
      }
    };
    void loadDocuments();
    return () => {
      active = false;
    };
  }, []);

  const uploadPDF = async () => {
    if (!files.length || isUploading) return;
    const formData = new FormData();
    files.forEach((file) => formData.append("files", file));
    setIsUploading(true);

    try {
      const response = await API.post("/upload/multiple", formData);
      const { successful, failed, results } = response.data;
      const failures = (results || [])
        .filter((result) => result.status === "failed")
        .map((result) => `${result.filename}: ${result.error}`);
      setMessage(
        `${successful} PDF(s) processed successfully.${failed ? ` ${failed} failed. ${failures.join(" ")}` : ""}`
      );
      await fetchDocuments();
      setFiles([]);
      const input = document.getElementById("pdf-upload-input");
      if (input) input.value = "";
    } catch (error) {
      setMessage(getErrorMessage(error, "Upload failed."));
    } finally {
      setIsUploading(false);
    }
  };

  const deleteDocument = async (document) => {
    try {
      if (document.document_id && !document.document_id.startsWith("legacy:")) {
        await API.delete(`/documents/${document.document_id}`);
      } else {
        await API.delete(`/document/${encodeURIComponent(document.pdf_name)}`);
      }
      await fetchDocuments();
    } catch (error) {
      setMessage(getErrorMessage(error, "Unable to delete the document."));
    }
  };

  const clearDocuments = async () => {
    if (!documents.length || isClearing) return;
    if (!window.confirm("Delete all uploaded PDFs and their indexed chunks?")) return;
    setIsClearing(true);
    try {
      const response = await API.delete("/clear");
      setMessage(response.data.message);
      setDocuments([]);
    } catch (error) {
      setMessage(getErrorMessage(error, "Unable to clear documents."));
    } finally {
      setIsClearing(false);
    }
  };

  return (
    <div className="upload-container">
      <h3>Upload PDF Document</h3>
      <div className="upload-box">
        <input
          id="pdf-upload-input"
          type="file"
          accept="application/pdf,.pdf"
          multiple
          onChange={(event) => setFiles(Array.from(event.target.files || []))}
        />
        <button onClick={uploadPDF} disabled={!files.length || isUploading}>
          {isUploading ? "Processing..." : `Upload ${files.length || ""} PDF${files.length === 1 ? "" : "s"}`}
        </button>
      </div>
      {message && <p className="message">{message}</p>}
      <div className="documents-section">
        <div className="documents-heading">
          <h4>Uploaded Documents</h4>
          <button
            className="clear-btn"
            onClick={clearDocuments}
            disabled={!documents.length || isClearing}
          >
            {isClearing ? "Clearing..." : "Clear all"}
          </button>
        </div>
        {documents.length === 0 ? (
          <p>No documents uploaded</p>
        ) : (
          documents.map((doc) => (
            <div key={doc.document_id || doc.pdf_name} className="document-card">
              <span>
                📄 {doc.pdf_name}
                {doc.chunk_count != null && (
                  <small className="chunk-count">{doc.chunk_count} chunks</small>
                )}
              </span>
              <button
                className="delete-btn"
                onClick={() => deleteDocument(doc)}
                aria-label={`Delete ${doc.pdf_name}`}
              >
                Delete
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

function parseDocuments(data) {
  if (Array.isArray(data.document_records)) return data.document_records;
  return (data.documents || []).map((pdfName) => ({
    document_id: null,
    pdf_name: pdfName,
  }));
}

function getErrorMessage(error, fallback) {
  const detail = error.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (detail?.message) return detail.message;
  return fallback;
}

export default UploadSection;