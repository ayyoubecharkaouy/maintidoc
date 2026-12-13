'use client';

import { useEffect, useRef, useState } from 'react';
import Maintenance from './maintenance';
import SessionGate from './session';

const manual = { name: 'Manuel SAN', url: '/api/document' };
const maxPdfSize = 50_000_000;

function isSearchPending(result) {
  return result.semantic_status !== 'error' && (result.ocr_status === 'indexing' ||
    result.semantic_status === 'loading' || result.semantic_status === 'indexing');
}

function DocumentSearch({ documentUrl, onExpired }) {
  const [mode, setMode] = useState('keyword');
  const [submission, setSubmission] = useState(null);
  const [searching, setSearching] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!submission) return;

    const controller = new AbortController();
    let timer;
    async function loadResults() {
      try {
        const response = await fetch(`${documentUrl}/search?${new URLSearchParams(submission)}`, {
          signal: controller.signal,
          cache: 'no-store',
        });
        const data = await response.json().catch(() => null);
        if (controller.signal.aborted) return;
        if (response.status === 401) {
          onExpired();
          return;
        }
        if (!response.ok) {
          setResult(null);
          setError(typeof data?.detail === 'string' ? data.detail : 'Impossible de rechercher dans ce PDF.');
          return;
        }
        setResult(data);
        if (isSearchPending(data) || data.answer?.status === 'generating') timer = setTimeout(loadResults, 3000);
      } catch {
        if (!controller.signal.aborted) {
          setResult(null);
          setError('Impossible de rechercher dans ce PDF.');
        }
      } finally {
        if (!controller.signal.aborted) setSearching(false);
      }
    }

    loadResults();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [documentUrl, onExpired, submission]);

  function search(event) {
    event.preventDefault();
    const q = event.currentTarget.elements.q.value.trim();
    setResult(null);
    setError('');
    if (!q) {
      setSubmission(null);
      setSearching(false);
      setError(mode === 'semantic' ? 'Saisis une question.' : 'Saisis un mot-clé.');
      return;
    }

    setSearching(true);
    setSubmission(mode === 'semantic' ? { q, mode, answer: 'true' } : { q });
  }

  const pending = result && isSearchPending(result);
  const answer = result?.answer;
  const showResults = result && answer?.status !== 'clarification' &&
    (!result.semantic_status || (!pending && result.semantic_status !== 'error'));

  return (
    <section className="page-text" aria-label="Recherche dans le PDF">
      <form className="page-form" role="search" onSubmit={search}>
        <label htmlFor="document-query">Rechercher dans le PDF</label>
        <input id="document-query" name="q" type="search" maxLength={160}
          placeholder={mode === 'semantic' ? 'Ex. Quels sont les avantages d’un SAN ?' : 'Ex. 1600-SM-LC-L'} required />
        <select aria-label="Mode de recherche" value={mode} onChange={(event) => {
          setMode(event.target.value);
          setSubmission(null);
          setSearching(false);
          setResult(null);
          setError('');
        }}>
          <option value="keyword">Par mots-clés</option>
          <option value="semantic">Par sens et mots-clés</option>
        </select>
        <button type="submit" disabled={searching}>{searching ? 'Recherche…' : 'Rechercher'}</button>
      </form>
      {error && <p className="document-error" role="alert">{error}</p>}
      {result && (
        <div className="search-results">
          {answer?.status === 'ready' && (
            <section className="document-answer" aria-labelledby="answer-heading">
              <h2 id="answer-heading">Réponse</h2>
              <p>{answer.text}</p>
              <div className="answer-sources" aria-label="Pages citées">
                {answer.pages.map((page) => (
                  <a key={page} href={`${documentUrl}#page=${page}`} target="_blank" rel="noreferrer">Page {page}</a>
                ))}
              </div>
            </section>
          )}
          {answer?.status === 'error' && <p className="document-error" role="alert">{answer.message}</p>}
          <p role="status">
            {answer?.status === 'clarification' && answer.message}
            {showResults && result.total === 0 && (pending ? 'Aucun résultat pour le moment.' :
              answer?.status === 'insufficient' ? 'Aucune réponse trouvée dans ce PDF.' : 'Aucune page trouvée.')}
            {showResults && result.total === 1 && '1 page trouvée.'}
            {showResults && result.total > 1 && `${result.total} pages trouvées.`}
            {showResults && result.total > result.results.length && ` Les ${result.results.length} premières sont affichées.`}
            {answer?.status === 'generating' && ' Rédaction de la réponse en cours.'}
            {answer?.status === 'insufficient' && result.total > 0 && ' Les passages trouvés ne suffisent pas pour répondre.'}
            {result.ocr_status === 'indexing' && pending && ' Analyse des images en cours.'}
            {result.semantic_status === 'loading' && (result.strategy === 'planning'
              ? ' Ollama choisit l’outil de recherche.' : ' Ollama prépare le modèle et la recherche reprendra automatiquement.')}
            {result.semantic_status === 'indexing' && ' Préparation de la recherche par sens.'}
            {pending && result.semantic_progress &&
              ` ${result.semantic_progress.indexed} passages analysés sur ${result.semantic_progress.total}.`}
          </p>
          {result.ocr_status === 'error' && <p className="document-error">La lecture des images a été interrompue.</p>}
          {result.semantic_status === 'error' && <p className="document-error" role="alert">{result.semantic_error}</p>}
          {showResults && result.results.length > 0 && (
            <ul>
              {result.results.map(({ page, excerpt, source }) => (
                <li key={page}>
                  <a href={`${documentUrl}#page=${page}`} target="_blank" rel="noreferrer">
                    Ouvrir la page {page}
                  </a>
                  {source === 'image' && <span className="search-source">Texte d’image</span>}
                  <p>{excerpt}</p>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}

function PageText({ documentUrl, pageCount, onExpired }) {
  const [result, setResult] = useState(null);
  const [reading, setReading] = useState(false);
  const [error, setError] = useState('');

  async function readPage(event) {
    event.preventDefault();
    const page = event.currentTarget.elements.pageNumber.valueAsNumber;
    setReading(true);
    setResult(null);
    setError('');

    try {
      const response = await fetch(`${documentUrl}/pages/${page}`, { cache: 'no-store' });
      const data = await response.json().catch(() => null);
      if (response.status === 401) {
        onExpired();
        return;
      }
      if (!response.ok) {
        setError(typeof data?.detail === 'string' ? data.detail : 'Impossible de lire cette page.');
        return;
      }
      setResult(data);
    } catch {
      setError('Impossible de lire cette page.');
    } finally {
      setReading(false);
    }
  }

  return (
    <section className="page-text" aria-label="Texte du PDF">
      <form className="page-form" onSubmit={readPage}>
        <label htmlFor="page-number">Page du PDF</label>
        <input id="page-number" name="pageNumber" type="number" min="1" max={pageCount} defaultValue="1" required />
        <button type="submit" disabled={reading}>{reading ? 'Lecture…' : 'Afficher le texte'}</button>
      </form>
      {error && <p className="document-error" role="alert">{error}</p>}
      {result && (
        <div className="page-result">
          <h2>Page {result.page} sur {result.page_count}</h2>
          {result.text && <pre>{result.text}</pre>}
          {result.image_text && (
            <div className="page-image-text">
              <h3>Texte détecté dans les images</h3>
              <pre>{result.image_text}</pre>
            </div>
          )}
          {result.image_error && <p className="document-error" role="alert">{result.image_error}</p>}
          {!result.text && !result.image_text && !result.image_error && <p>Aucun texte détecté sur cette page.</p>}
        </div>
      )}
    </section>
  );
}

function Workspace({ session, onExpired, logout, busy, error: sessionError }) {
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
        headers: { 'Content-Type': 'application/pdf', 'X-CSRF-Token': session.csrf_token },
        body: file,
      });
      if (response.status === 401) {
        onExpired();
        return;
      }
      if (!response.ok) {
        const result = await response.json().catch(() => null);
        setError(typeof result?.detail === 'string' ? result.detail : 'Impossible d’envoyer ce PDF.');
        return;
      }

      const { id, page_count: pageCount } = await response.json();
      setActiveDocument({ name: file.name, url: `/api/documents/${id}`, pageCount });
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
          <p>MaintiDoc · {session.username} · {session.role === 'technician' ? 'Technicien' : 'Lecteur'}</p>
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
            {uploading ? 'Importation et extraction…' : 'Choisir un PDF'}
          </button>
          <a href={activeDocument.url} target="_blank" rel="noreferrer">
            Ouvrir le PDF
          </a>
          <button type="button" onClick={logout} disabled={busy}>Se déconnecter</button>
        </div>
      </header>
      {sessionError && <p className="document-error" role="alert">{sessionError}</p>}
      {error && <p className="document-error" role="alert">{error}</p>}
      <DocumentSearch key={`search:${activeDocument.url}`} documentUrl={activeDocument.url} onExpired={onExpired} />
      <PageText key={`text:${activeDocument.url}`} documentUrl={activeDocument.url} pageCount={activeDocument.pageCount}
        onExpired={onExpired} />
      <Maintenance session={session} onExpired={onExpired} />
      <iframe className="document-viewer" src={activeDocument.url} title={`Aperçu de ${activeDocument.name}`} />
    </main>
  );
}

export default function Home() {
  return <SessionGate>{(state) => <Workspace {...state} />}</SessionGate>;
}
