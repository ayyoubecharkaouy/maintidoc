'use client';

import { useRef, useState } from 'react';

const manual = { name: 'Manuel SAN', url: '/api/document' };
const maxPdfSize = 50_000_000;

export default function Home() {
  const fileInput = useRef(null);
  const [activeDocument, setActiveDocument] = useState(manual);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState('');

  async function selectPdf(event) {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = '';
    if (!file) return;

    setError('');
    if (!/\.pdf$/i.test(file.name)) {
      setError('Choisis un fichier PDF.');
      return;
    }
    if (file.size > maxPdfSize) {
      setError('Le PDF dépasse 50 Mo.');
      return;
    }

    setUploading(true);
    try {
      const response = await fetch('/api/documents', {
        method: 'POST',
        headers: { 'Content-Type': 'application/pdf' },
        body: file,
      });
      if (!response.ok) {
        const result = await response.json().catch(() => null);
        setError(typeof result?.detail === 'string' ? result.detail : 'Impossible d’envoyer ce PDF.');
        return;
      }

      const { id } = await response.json();
      setActiveDocument({ name: file.name, url: `/api/documents/${id}` });
    } catch {
      setError('Impossible d’envoyer ce PDF.');
    } finally {
      setUploading(false);
    }
  }

  return (
    <main className="document-page">
      <header className="document-header">
        <div>
          <p>MaintiDoc</p>
          <h1>{activeDocument.name}</h1>
        </div>
        <div className="document-actions">
          {activeDocument.url !== manual.url && (
            <button type="button" onClick={() => {
              setActiveDocument(manual);
              setError('');
            }} disabled={uploading}>
              Revenir au manuel SAN
            </button>
          )}
          <input ref={fileInput} type="file" accept=".pdf,application/pdf" hidden onChange={selectPdf} />
          <button type="button" onClick={() => fileInput.current?.click()} disabled={uploading}>
            {uploading ? 'Envoi du PDF…' : 'Choisir un PDF'}
          </button>
          <a href={activeDocument.url} target="_blank" rel="noreferrer">
            Ouvrir le PDF
          </a>
        </div>
      </header>
      {error && <p className="document-error" role="alert">{error}</p>}
      <iframe className="document-viewer" src={activeDocument.url} title={`Aperçu de ${activeDocument.name}`} />
    </main>
  );
}
