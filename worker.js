/**
 * PupilTouch Cloudflare Worker
 * Serves static web assets via the ASSETS binding and provides a lightweight
 * health endpoint with structured JSON logging.
 */
export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname === '/api/health') {
      const payload = {
        status: 'ok',
        service: 'pupil-touch-demo',
        timestamp: new Date().toISOString(),
      };
      console.log(JSON.stringify({ message: 'health_check', path: url.pathname, status: 200 }));
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: {
          'content-type': 'application/json; charset=utf-8',
          'cache-control': 'no-store',
        },
      });
    }

    if (env.ASSETS) {
      return env.ASSETS.fetch(request);
    }

    return new Response('Not Found', { status: 404 });
  },
};
