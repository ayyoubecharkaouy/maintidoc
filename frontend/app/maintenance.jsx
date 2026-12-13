'use client';

import { useState } from 'react';
import TicketForm from './ticket-form';

const ticketStatus = { open: 'Ouvert', in_progress: 'En cours' };
const dateFormat = new Intl.DateTimeFormat('fr-FR', { dateStyle: 'medium', timeZone: 'UTC' });

export default function Maintenance({ session, onExpired }) {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  async function consult(event) {
    event.preventDefault();
    const id = event.currentTarget.elements.equipmentId.value.trim();
    setResult(null);
    setError('');
    if (!id) {
      setError('Saisis l’identifiant de l’équipement.');
      return;
    }

    setLoading(true);
    try {
      const response = await fetch(`/api/maintenance/equipment/${encodeURIComponent(id)}`, { cache: 'no-store' });
      const data = await response.json().catch(() => null);
      if (response.status === 401) {
        onExpired();
        return;
      }
      if (!response.ok || !data?.equipment) {
        setError(typeof data?.detail === 'string' ? data.detail :
          response.status === 422 ? 'Utilise uniquement des lettres, des chiffres et des tirets.' :
            'Impossible de consulter les données de maintenance.');
        return;
      }
      setResult(data);
    } catch {
      setError('Impossible de consulter les données de maintenance.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <details className="page-text">
      <summary>Maintenance</summary>
      <p>Données de démonstration. Essaie <code>SAN-SW-001</code>.</p>
      <form className="page-form" onSubmit={consult}>
        <label htmlFor="equipment-id">Identifiant de l’équipement</label>
        <input id="equipment-id" name="equipmentId" type="search" maxLength={40}
          placeholder="SAN-SW-001" disabled={loading} required />
        <button type="submit" disabled={loading}>{loading ? 'Consultation…' : 'Consulter'}</button>
      </form>
      {error && <p className="document-error" role="alert">{error}</p>}
      <div aria-live="polite" aria-busy={loading}>
        {result && (
          <section className="page-result" aria-labelledby="equipment-heading">
            <h2 id="equipment-heading">{result.equipment.name} ({result.equipment.id})</h2>
            <h3>Historique</h3>
            {result.interventions.length === 0 ? <p>Aucune intervention enregistrée.</p> : (
              <ul>
                {result.interventions.map(({ date, description }) => (
                  <li key={`${date}-${description}`}><time dateTime={date}>{dateFormat.format(new Date(date))}</time> — {description}</li>
                ))}
              </ul>
            )}
            <h3>Tickets ouverts</h3>
            {result.tickets.length === 0 ? <p>Aucun ticket ouvert.</p> : (
              <ul>
                {result.tickets.map(({ id, title, status, description }) => (
                  <li key={id}>
                    {id} — {title} ({ticketStatus[status]})
                    {description && <div className="ticket-description">{description}</div>}
                  </li>
                ))}
              </ul>
            )}
            {session.role === 'technician' && (
              <TicketForm key={result.equipment.id} equipmentId={result.equipment.id}
                csrfToken={session.csrf_token} onExpired={onExpired} onCreated={(ticket) => {
                  const equipmentId = result.equipment.id;
                  setResult((current) => {
                    if (current?.equipment.id !== equipmentId || current.tickets.some(({ id }) => id === ticket.id)) {
                      return current;
                    }
                    return { ...current, tickets: [ticket, ...current.tickets] };
                  });
                }} />
            )}
          </section>
        )}
      </div>
    </details>
  );
}
