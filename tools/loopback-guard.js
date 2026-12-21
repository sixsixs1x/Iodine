export function enforceLoopbackRequest(req, res, server) {
  const boundPort = server.address()?.port;
  const hostHdr = (req.headers.host || "").toLowerCase();
  const allowedHosts = new Set([
    `127.0.0.1:${boundPort}`,
    `localhost:${boundPort}`,
    `[::1]:${boundPort}`,
  ]);
  if (!allowedHosts.has(hostHdr)) {
    res.writeHead(403);
    res.end("forbidden host");
    return false;
  }
  const originHdr = (req.headers.origin || "").toLowerCase();
  if (originHdr) {
    const allowedOrigins = new Set([
      `http://127.0.0.1:${boundPort}`,
      `http://localhost:${boundPort}`,
      `http://[::1]:${boundPort}`,
    ]);
    if (!allowedOrigins.has(originHdr)) {
      res.writeHead(403);
      res.end("forbidden origin");
      return false;
    }
  }
  const fetchSite = (req.headers["sec-fetch-site"] || "").toLowerCase();
  if (fetchSite && fetchSite !== "same-origin" && fetchSite !== "none") {
    res.writeHead(403);
    res.end("forbidden cross-site request");
    return false;
  }
  return true;
}
