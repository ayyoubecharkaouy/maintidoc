'use client';

import { useCallback, useEffect, useState } from 'react';

export default function SessionGate({ children }) {
  const [session, setSession] = useState(null);
  const [checking, setChecking] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    async function restoreSession() {
      try {
        const response = await fetch('/api/auth/session', { cache: 'no-store', signal: controller.signal });
        if (response.ok) setSession(await response.json());
      } catch {
        if (!controller.signal.aborted) setError('Impossible de vérifier la connexion.');
      } finally {
        if (!controller.signal.aborted) setChecking(false);
      }
    }
    restoreSession();
    return () => controller.abort();
  }, []);

  const sessionExpired = useCallback(() => {
    setSession(null);
    setError('Ta session a expiré. Reconnecte-toi.');
  }, []);

  async function login(event) {
    event.preventDefault();
    const { username, password } = event.currentTarget.elements;
    setBusy(true);
    setError('');
    try {
      const response = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-MaintiDoc-Login': '1' },
        body: JSON.stringify({ username: username.value, password: password.value }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data?.role) {
        setError(typeof data?.detail === 'string' ? data.detail : 'Impossible de se connecter.');
        return;
      }
      password.value = '';
      setSession(data);
    } catch {
      setError('Impossible de se connecter.');
    } finally {
      setBusy(false);
    }
  }

  async function logout() {
    setBusy(true);
    setError('');
    try {
      const response = await fetch('/api/auth/logout', {
        method: 'POST', headers: { 'X-CSRF-Token': session.csrf_token },
      });
      if (!response.ok && response.status !== 401) {
        setError('Impossible de se déconnecter.');
        return;
      }
      setSession(null);
    } catch {
      setError('Impossible de se déconnecter.');
    } finally {
      setBusy(false);
    }
  }

  if (session) {
    return children({ session, onExpired: sessionExpired, logout, busy, error });
  }

  return (
    <main className="document-page">
      <header className="document-header"><h1>MaintiDoc</h1></header>
      <section className="page-text" aria-label="Connexion">
        {error && <p className="document-error" role="alert">{error}</p>}
        {checking ? <p role="status">Vérification de la connexion…</p> : (
          <form className="page-form ticket-fields" onSubmit={login}>
            <label htmlFor="login-username">Identifiant</label>
            <input id="login-username" name="username" autoComplete="username" maxLength={64} required disabled={busy} />
            <label htmlFor="login-password">Mot de passe</label>
            <input id="login-password" name="password" type="password" autoComplete="current-password"
              maxLength={256} required disabled={busy} />
            <button type="submit" disabled={busy}>{busy ? 'Connexion…' : 'Se connecter'}</button>
          </form>
        )}
      </section>
    </main>
  );
}
