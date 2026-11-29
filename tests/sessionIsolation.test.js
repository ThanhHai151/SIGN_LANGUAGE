import test from 'node:test';
import assert from 'node:assert/strict';
import {
  getClientSessionId,
  generateClientSessionId,
  isValidClientSessionId,
  markClientSessionReloading,
  resetClientSessionForTesting,
  getClientSentenceEpoch,
  bumpClientSentenceEpoch,
  clearCurrentSentence,
} from '../src/services/api.js';

function createMockSessionStorage(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    getItem(k) {
      return store.has(k) ? store.get(k) : null;
    },
    setItem(k, v) {
      store.set(k, String(v));
    },
    removeItem(k) {
      store.delete(k);
    },
    clear() {
      store.clear();
    },
    _dump() {
      return Object.fromEntries(store.entries());
    },
  };
}

test('Frontend Session ID: generates valid high-entropy ID and persists in sessionStorage', () => {
  resetClientSessionForTesting();
  const mockStorage = createMockSessionStorage();
  globalThis.sessionStorage = mockStorage;
  globalThis.window = { opener: null };

  const sid1 = getClientSessionId();
  assert.equal(isValidClientSessionId(sid1), true);
  assert.match(sid1, /^sess_[a-f0-9]{32}$/);
  assert.equal(mockStorage.getItem('vsl_session_id'), sid1);

  // Subsequent calls in same tab return identical Session ID
  const sid2 = getClientSessionId();
  assert.equal(sid2, sid1);
});

test('TC16: Refreshing the same tab preserves the existing Session ID from sessionStorage', () => {
  resetClientSessionForTesting();
  const mockStorage = createMockSessionStorage();
  globalThis.sessionStorage = mockStorage;
  globalThis.window = { opener: null };

  const originalSid = getClientSessionId();
  // Simulate beforeunload/pagehide marking tab reload
  markClientSessionReloading();
  // Simulate fresh JS context on reload with same sessionStorage
  resetClientSessionForTesting();

  const reloadedSid = getClientSessionId();
  assert.equal(reloadedSid, originalSid);
});

test('TC17: Opening a new tab from an existing tab (window.opener / BroadcastChannel conflict) rotates to a new Session ID', () => {
  resetClientSessionForTesting();
  const existingSid = generateClientSessionId();
  // Cloned sessionStorage from parent tab, with window.opener set and no reload mark
  const clonedStorage = createMockSessionStorage({ vsl_session_id: existingSid });
  globalThis.sessionStorage = clonedStorage;
  globalThis.window = { opener: {} };

  const newTabSid = getClientSessionId();
  assert.notEqual(newTabSid, existingSid);
  assert.equal(isValidClientSessionId(newTabSid), true);
  assert.equal(clonedStorage.getItem('vsl_session_id'), newTabSid);
});

test('Fallback in RAM when sessionStorage throws SecurityError', () => {
  resetClientSessionForTesting();
  globalThis.sessionStorage = {
    getItem() {
      throw new Error('SecurityError: storage disabled');
    },
    setItem() {
      throw new Error('SecurityError: storage disabled');
    },
    removeItem() {
      throw new Error('SecurityError: storage disabled');
    },
  };
  globalThis.window = { opener: null };

  const sid1 = getClientSessionId();
  const sid2 = getClientSessionId();
  assert.equal(isValidClientSessionId(sid1), true);
  assert.equal(sid1, sid2);
  resetClientSessionForTesting();
});

test('Duplicate Tab with window.opener === null rotates Session ID synchronously before any request', () => {
  resetClientSessionForTesting();
  const parentSid = generateClientSessionId();
  const clonedStorage = createMockSessionStorage({ vsl_session_id: parentSid });
  globalThis.sessionStorage = clonedStorage;
  globalThis.window = { opener: null };

  const dupSid = getClientSessionId();
  assert.notEqual(dupSid, parentSid);
  assert.equal(isValidClientSessionId(dupSid), true);
  assert.equal(clonedStorage.getItem('vsl_session_id'), dupSid);
  resetClientSessionForTesting();
});

test('clearCurrentSentence bumps client sentence_epoch synchronously and sends it in X-Session-ID request', async () => {
  resetClientSessionForTesting();
  globalThis.sessionStorage = createMockSessionStorage();
  globalThis.window = { opener: null };
  const calls = [];
  const prevFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    return { ok: true, json: async () => ({ success: true, data: { sentence: '' } }) };
  };
  try {
    assert.equal(getClientSentenceEpoch(), 0);
    bumpClientSentenceEpoch();
    assert.equal(getClientSentenceEpoch(), 1);
    await clearCurrentSentence();
    assert.equal(getClientSentenceEpoch(), 2);
    assert.equal(calls.length, 1);
    const parsedBody = JSON.parse(calls[0].init.body);
    assert.equal(parsedBody.sentence_epoch, 2);
    assert.equal(calls[0].init.headers['X-Session-ID'], getClientSessionId());
  } finally {
    globalThis.fetch = prevFetch;
    resetClientSessionForTesting();
  }
});

test('Same-tab Refresh preserves sentence_epoch >= backend after multiple clears, while Duplicate Tab resets epoch to 0', async () => {
  resetClientSessionForTesting();
  const mockStorage = createMockSessionStorage();
  globalThis.sessionStorage = mockStorage;
  globalThis.window = { opener: null };
  const prevFetch = globalThis.fetch;
  globalThis.fetch = async () => ({ ok: true, json: async () => ({ success: true, data: { sentence: '' } }) });

  try {
    const sidA = getClientSessionId();
    // Clear 3 lần trước khi Refresh
    await clearCurrentSentence();
    await clearCurrentSentence();
    await clearCurrentSentence();
    assert.equal(getClientSentenceEpoch(), 3);
    assert.equal(mockStorage.getItem('vsl_sentence_epoch'), `${sidA}:3`);

    // Refresh cùng tab -> giữ nguyên sidA VÀ giữ nguyên epoch=3 (không tụt về 0)
    markClientSessionReloading();
    resetClientSessionForTesting();
    const reloadedSid = getClientSessionId();
    assert.equal(reloadedSid, sidA);
    assert.equal(getClientSentenceEpoch(), 3);

    // Chuyển mode / tắt camera sau refresh tiếp tục tăng tuần tự từ 3 -> 4
    assert.equal(bumpClientSentenceEpoch(), 4);
    assert.equal(mockStorage.getItem('vsl_sentence_epoch'), `${sidA}:4`);

    // Duplicate Tab nhân bản storage (không có reload mark) -> xoay sid mới VÀ đặt epoch=0
    const clonedStorage = createMockSessionStorage(mockStorage._dump());
    resetClientSessionForTesting();
    globalThis.sessionStorage = clonedStorage;
    const dupSid = getClientSessionId();
    assert.notEqual(dupSid, sidA);
    assert.equal(getClientSentenceEpoch(), 0);
    assert.equal(clonedStorage.getItem('vsl_sentence_epoch'), `${dupSid}:0`);
  } finally {
    globalThis.fetch = prevFetch;
    resetClientSessionForTesting();
  }
});
