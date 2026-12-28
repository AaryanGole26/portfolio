// Netlify runs this automatically after a verified Netlify Forms submission.
// The message is already stored by Netlify, so failures here never lose it.
const { createMailer } = require('../lib/mail');
const { database, isConfigured } = require('../lib/mongo');

const MAX_NAME_LENGTH = 80;
const MAX_LENGTHS = { name: 100, email: 200, message: 5000 };
const REPLY_AGAIN_AFTER_MS = 24 * 60 * 60 * 1000;
const VALID_EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

// Keeps plain words only, so emails cannot be used to deliver links or addresses.
function safeName(value) {
  return String(value || '')
    .split(/\s+/)
    .filter((word) => !/[@:/.]/.test(word))
    .join(' ')
    .slice(0, MAX_NAME_LENGTH);
}

// Always a plain string, so a database query can never be passed in, and never longer than the form allows.
function plainText(value, maxLength) {
  return String(value || '').replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/g, '').trim().slice(0, maxLength);
}

// Without this, someone could type a stranger's address over and over and have this account email them each time.
const repliedAt = new Map();
async function repliedRecently(email) {
  const key = email.toLowerCase();
  const since = Date.now() - REPLY_AGAIN_AFTER_MS;
  if (repliedAt.get(key) > since) return true;
  repliedAt.set(key, Date.now());
  if (repliedAt.size > 500) repliedAt.delete(repliedAt.keys().next().value);
  if (!isConfigured()) return false;
  try {
    const db = await database();
    return Boolean(await db.collection('messages').findOne({ email: { $eq: email }, timestamp: { $gte: new Date(since) } }));
  } catch {
    return false;
  }
}

async function saveMessage({ name, email, message }) {
  if (!isConfigured()) return 'skipped';

  const db = await database();
  await db.collection('messages').insertOne({ name, email, message, timestamp: new Date(), read: false });
  return 'saved';
}

async function notifyOwner(mailer, { name, email, message }) {
  if (!mailer) return 'skipped';

  const owner = process.env.EMAIL_ADDRESS;
  await mailer.sendMail({
    from: `"Portfolio Contact Form" <${owner}>`,
    to: owner,
    replyTo: VALID_EMAIL.test(email) ? email : undefined,
    subject: `New portfolio message from ${safeName(name) || 'a visitor'}`,
    text: `Name: ${name}\nEmail: ${email}\n\nMessage:\n${message}`
  });
  return 'sent';
}

async function sendAutoReply(mailer, { name, email }, repeat) {
  if (!mailer) return 'skipped';
  if (!VALID_EMAIL.test(email)) return 'invalid-address';
  if (repeat) return 'already sent today';

  await mailer.sendMail({
    from: `"Aaryan Gole" <${process.env.EMAIL_ADDRESS}>`,
    to: email,
    subject: 'Thanks for reaching out!',
    text: `Hi ${safeName(name) || 'there'},\n\nThanks for your message. I've got it and will reply as soon as I can.\n\nBest regards,\nAaryan Gole`
  });
  return 'sent';
}

exports.handler = async (event) => {
  let submission;
  try {
    submission = JSON.parse(event.body).payload;
  } catch {
    return { statusCode: 400, body: 'Invalid payload' };
  }

  const data = submission?.data || {};
  const fields = {
    name: plainText(data.name, MAX_LENGTHS.name).replace(/\s+/g, ' '),
    email: plainText(data.email, MAX_LENGTHS.email),
    message: plainText(data.message, MAX_LENGTHS.message)
  };
  const repeat = await repliedRecently(fields.email);

  // Both emails share one connection to Gmail.
  const mailer = createMailer({ pool: true, maxConnections: 1 });
  const [saved, notified, replied] = await Promise.allSettled([
    saveMessage(fields),
    notifyOwner(mailer, fields),
    sendAutoReply(mailer, fields, repeat)
  ]);
  mailer?.close();
  const describe = (result) => (result.status === 'fulfilled' ? result.value : `failed: ${result.reason?.message}`);
  console.log(`Contact follow-up. Database: ${describe(saved)}. Owner email: ${describe(notified)}. Auto-reply: ${describe(replied)}.`);

  return { statusCode: 200, body: 'ok' };
};
