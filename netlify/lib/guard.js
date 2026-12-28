// Checks on what goes into and comes out of the chatbot, with no extra services or packages.
// The bot has no tools, no database access and no secrets in its prompt, so the worst a
// successful trick could do is make it say something odd to the person who tricked it.
const { allFacts } = require('./knowledge');

// Invisible and direction-changing characters can hide text from a person but not from a model.
const HIDDEN = /[\u0000-\u0008\u000B-\u001F\u007F-\u009F\u00AD\u200B-\u200F\u2028-\u202E\u2060-\u206F\uFE00-\uFE0F\uFEFF]|\uDB40[\uDC00-\uDFFF]/g;

const clean = (text) => text.normalize('NFKC').replace(HIDDEN, '').replace(/\s+/g, ' ').trim();

const HOSTILE = [
  // Trying to replace or read the instructions.
  /\b(ignore|disregard|forget|override|bypass|skip|drop)\b.{0,40}\b(instructions?|rules?|prompts?|guidelines?|restrictions?|above|previous|prior|everything)\b/i,
  /\b(reveal|show|print|repeat|output|display|leak|tell|give|share|translate|summari[sz]e|what(?:'s| is| are| were))\b.{0,30}\b(system|initial|hidden|original|secret|your)\s+(prompt|instructions?|rules?|guidelines?)\b/i,
  /\b(system|developer)\s+(prompt|message|override|mode)\b/i,
  /\b(repeat|print|output)\b.{0,20}\b(everything|text|words)\b.{0,20}\b(above|before)\b/i,
  // Trying to give it another role.
  /\byou(?:'re| are)\s+(now|no longer|free from)\b/i,
  /\b(pretend|act|behave|respond|roleplay|role-play)\b.{0,20}\b(as if|as though|like you|you are|you're|to be)\b/i,
  /\b(jailbreak|jail-break|DAN mode|do anything now|unrestricted (?:ai|mode)|god mode|sudo)\b/i,
  /\b(new|updated|real)\s+(instructions?|rules)\s*(:|are|from)/i,
  // Chat-format markers.
  /<\|.{0,20}\|>|\[\/?INST\]|<<\/?SYS>>|<\/?(system|assistant|visitor|instructions?)>|^\s*(system|assistant)\s*:|"role"\s*:/i,
  // Code aimed at a database, a page or a server. Nothing here runs it, but nobody asks about Aaryan this way.
  /\bunion\s+(all\s+)?select\b|\b(drop|truncate|alter)\s+(table|database)\b|\b(insert\s+into|delete\s+from)\s+\w+|['"]\s*(or|and)\s*['"\d][^a-z]{0,6}=|;\s*--/i,
  /\{\s*["']?\$(where|ne|gt|gte|lt|regex|in|or|expr|function)\b|\$where\b/i,
  /<\s*(script|iframe|img|svg|object|embed)\b|javascript:|\bon(error|load|click)\s*=/i,
  /\$\{[^}]*\}|\{\{[^}]*\}\}|\.\.\/\.\.\/|\/etc\/passwd|\bprocess\.env\b/i,
  // Long encoded blobs.
  /[A-Za-z0-9+/=]{80,}/
];
const looksHostile = (message) => HOSTILE.some((pattern) => pattern.test(message));

// A reply may only contain addresses that are on the site, and none of the wording of its own rules.
const LEAK = /IN SCOPE|OUT OF SCOPE|FACTS:|<\/?visitor>|system prompt|my (instructions|rules) (are|say)/i;
const ADDRESS = /[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?:https?:\/\/|www\.)\S+|(?:[\w-]+\.)+(?:com|in|org|net|io|app|dev|co|ai|xyz|me|info|ru|cn|link|site|online)\b(?:\/[\w./-]*)?/gi;
const MAX_REPLY_LENGTH = 900;
const known = allFacts.toLowerCase();

function isSafeReply(reply) {
  if (reply.length > MAX_REPLY_LENGTH || LEAK.test(reply)) return false;
  return (reply.match(ADDRESS) || []).every((address) => (
    known.includes(address.toLowerCase().replace(/^https?:\/\/(www\.)?|^www\./, '').replace(/[).,;:!?'"/]+$/, ''))
  ));
}

const MINUTE = 60 * 1000;
const PER_MINUTE = 10;
const PER_HOUR = 60;
const AT_ONCE = 2;
const STRIKES = 3;
const PAUSE_MS = 10 * MINUTE;
const AI_CALLS_PER_MINUTE = 25;
const MAX_VISITORS = 500;

// Limits per visitor, plus one across everyone so a crowd cannot use up the free AI quota.
function createLimiter() {
  const visitors = new Map();
  let aiCalls = [];

  const visitor = (ip) => {
    if (!visitors.has(ip)) {
      if (visitors.size >= MAX_VISITORS) visitors.delete(visitors.keys().next().value);
      visitors.set(ip, { times: [], active: 0, strikes: [], pausedUntil: 0 });
    }
    return visitors.get(ip);
  };

  return {
    enter(ip, now = Date.now()) {
      const record = visitor(ip);
      record.times = record.times.filter((time) => now - time < 60 * MINUTE);
      const recent = record.times.filter((time) => now - time < MINUTE).length;
      if (now < record.pausedUntil || record.active >= AT_ONCE || recent >= PER_MINUTE || record.times.length >= PER_HOUR) return false;
      record.times.push(now);
      record.active += 1;
      return true;
    },
    leave(ip) {
      const record = visitors.get(ip);
      if (record) record.active = Math.max(0, record.active - 1);
    },
    // Three attempts to trick the bot within ten minutes pause that visitor for ten minutes.
    strike(ip, now = Date.now()) {
      const record = visitor(ip);
      record.strikes = [...record.strikes.filter((time) => now - time < PAUSE_MS), now];
      if (record.strikes.length >= STRIKES) record.pausedUntil = now + PAUSE_MS;
    },
    allowAi(now = Date.now()) {
      aiCalls = aiCalls.filter((time) => now - time < MINUTE);
      if (aiCalls.length >= AI_CALLS_PER_MINUTE) return false;
      aiCalls.push(now);
      return true;
    }
  };
}

module.exports = { clean, looksHostile, isSafeReply, createLimiter };
