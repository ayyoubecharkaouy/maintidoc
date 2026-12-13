'use client';

import { useState } from 'react';

export default function TicketForm({ equipmentId, csrfToken, onExpired, onCreated }) {
  const [details, setDetails] = useState({ title: '', description: '' });
  const [draft, setDraft] = useState(null);
  const [created, setCreated] = useState(null);
  const [busy, setBusy] = useState(false);
  const [confirmationStarted, setConfirmationStarted] = useState(false);
  const [error, setError] = useState('');

  async function send(url, body, onSuccess, errorMessage) {
    setBusy(true);
    setError('');
    try {
      const response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrfToken },
        body: JSON.stringify(body),
      });
      const data = await response.json().catch(() => null);
      if (response.status === 401) {
        onExpired();
        return;
      }
      if (!response.ok || !data?.id) {
        setError(typeof data?.detail === 'string' ? data.detail : errorMessage);
        return;
      }
      onSuccess(data);
    } catch {
      setError(errorMessage);
    } finally {
      setBusy(false);
    }
  }

  function prepare(event) {
    event.preventDefault();
    if (!details.title.trim() || !details.description.trim()) {
      setError('Renseigne un titre et une description.');
      return;
    }
    send(`/api/maintenance/equipment/${encodeURIComponent(equipmentId)}/ticket-drafts`,
      details, setDraft, 'Impossible de préparer le brouillon.');
  }

  function confirm() {
    setConfirmationStarted(true);
    send(`/api/maintenance/ticket-drafts/${draft.id}/approve`, { confirmed: true }, (ticket) => {
      onCreated(ticket);
      setCreated(ticket);
    }, 'Impossible de confirmer la création. Tu peux réessayer avec le même brouillon.');
  }

  return (
    <details className="ticket-form">
      <summary>Préparer un ticket</summary>
      {created ? (
        <>
          <p role="status">Ticket {created.id} créé.</p>
          <div className="page-form">
            <button type="button" onClick={() => {
              setCreated(null);
              setDraft(null);
              setDetails({ title: '', description: '' });
              setConfirmationStarted(false);
            }}>Préparer un autre ticket</button>
          </div>
        </>
      ) : draft ? (
        <section aria-labelledby="ticket-review">
          <h3 id="ticket-review">Vérifier le brouillon</h3>
          <p><strong>{draft.title}</strong></p>
          <p className="ticket-description">{draft.description}</p>
          <div className="page-form">
            <button type="button" disabled={busy} onClick={confirm}>
              {busy ? 'Création…' : confirmationStarted ? 'Réessayer la confirmation' : 'Confirmer la création'}
            </button>
            {!confirmationStarted && <button type="button" onClick={() => setDraft(null)}>Modifier</button>}
          </div>
        </section>
      ) : (
        <form className="page-form ticket-fields" onSubmit={prepare}>
          <label htmlFor="ticket-title">Titre</label>
          <input id="ticket-title" maxLength={120} value={details.title}
            onChange={(event) => setDetails({ ...details, title: event.target.value })} disabled={busy} required />
          <label htmlFor="ticket-description">Description</label>
          <textarea id="ticket-description" maxLength={2000} rows={3} value={details.description}
            onChange={(event) => setDetails({ ...details, description: event.target.value })} disabled={busy} required />
          <button type="submit" disabled={busy}>{busy ? 'Préparation…' : 'Vérifier le brouillon'}</button>
        </form>
      )}
      {error && <p className="document-error" role="alert">{error}</p>}
    </details>
  );
}
