export default function Home() {
  const documentUrl = '/api/document';

  return (
    <main className="document-page">
      <header className="document-header">
        <div>
          <p>MaintiDoc</p>
          <h1>Manuel SAN</h1>
        </div>
        <a href={documentUrl} target="_blank" rel="noreferrer">
          Ouvrir le PDF
        </a>
      </header>
      <iframe className="document-viewer" src={documentUrl} title="Manuel SAN au format PDF" />
    </main>
  );
}
