// The chatbot's address. The work happens in netlify/lib/chat.js.
import { answer } from '../lib/chat.js';

export default async (request, context) => {
  const reply = await answer({
    method: request.method,
    headers: { origin: request.headers.get('origin'), host: new URL(request.url).host },
    body: request.method === 'POST' ? await request.text() : '',
    ip: context.ip
  });
  return new Response(reply.body, { status: reply.statusCode, headers: reply.headers });
};

// Netlify counts these across all visitors and instances, and turns extra requests away before this code runs.
export const config = {
  path: '/api/chat',
  rateLimit: { windowLimit: 15, windowSize: 60, aggregateBy: ['ip', 'domain'] }
};
