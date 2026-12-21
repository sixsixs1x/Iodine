mergeInto(LibraryManager.library, {
  eh_host_vfs_open: function (guestPathPtr, createDisp, outSizePtr, outIsDirPtr) {
    var path = UTF8ToString(guestPathPtr);
    if (!globalThis.__ehVfsFds) {
      globalThis.__ehVfsFds = new Map();
      globalThis.__ehNextFd = 1;
    }
    try {
      var disp = (createDisp >>> 0);
      var isMutating = (disp & 0xff) !== 1;
      var info = !isMutating && globalThis.__ehReadOnlyStat && globalThis.__ehReadOnlyStat(path);
      if (!info) {
        var xhr = new XMLHttpRequest();
        var url = (isMutating ? '/eh-vfs/open?path=' : '/eh-vfs/stat?path=') +
          encodeURIComponent(path) + (isMutating ? '&create=' + disp : '');
        xhr.open(isMutating ? 'POST' : 'GET', url, false);
        xhr.send(null);
        if (xhr.status !== 200) return -1;
        info = JSON.parse(xhr.responseText);
      }
      if (!info || !info.exists) return -1;
      var fd = globalThis.__ehNextFd++;
      globalThis.__ehVfsFds.set(fd, {
        path: info.canonicalPath || path,
        size: info.size || 0,
        isDir: !!info.isDir,
        writable: !!info.writable,
      });
      if (outSizePtr) {
        HEAPU32[outSizePtr >> 2] = (info.size >>> 0);
        HEAPU32[(outSizePtr >> 2) + 1] = Math.floor((info.size || 0) / 4294967296) >>> 0;
      }
      if (outIsDirPtr) {
        HEAP32[outIsDirPtr >> 2] = info.isDir ? 1 : 0;
      }
      return fd;
    } catch (e) {
      return -1;
    }
  },

  eh_host_vfs_stat: function (guestPathPtr, outSizePtr, outIsDirPtr) {
    var path = UTF8ToString(guestPathPtr);
    try {
      var info = globalThis.__ehReadOnlyStat && globalThis.__ehReadOnlyStat(path);
      if (!info) {
        var xhr = new XMLHttpRequest();
        xhr.open('GET', '/eh-vfs/stat?path=' + encodeURIComponent(path), false);
        xhr.send(null);
        if (xhr.status !== 200) return -1;
        info = JSON.parse(xhr.responseText);
      }
      if (!info || !info.exists) return -1;
      if (outSizePtr) {
        HEAPU32[outSizePtr >> 2] = (info.size >>> 0);
        HEAPU32[(outSizePtr >> 2) + 1] = Math.floor((info.size || 0) / 4294967296) >>> 0;
      }
      if (outIsDirPtr) {
        HEAP32[outIsDirPtr >> 2] = info.isDir ? 1 : 0;
      }
      return 0;
    } catch (e) {
      return -1;
    }
  },

  eh_host_vfs_pread: function (guestPathPtr, offsetLo, offsetHi, dstPtr, len) {
    var path = UTF8ToString(guestPathPtr);
    var offset, dst, length;
    if (typeof offsetLo === 'bigint') {
      offset = Number(offsetLo);
      dst = offsetHi >>> 0;
      length = dstPtr >>> 0;
    } else {
      offset = (offsetLo >>> 0) + (offsetHi >>> 0) * 4294967296;
      dst = dstPtr >>> 0;
      length = len >>> 0;
    }
    if (!path || length === 0) return 0;

    var fetchVfsBytes = function (url) {
      var lastStatus = 0;
      var lastErr = '';
      for (var attempt = 1; attempt <= 3; attempt++) {
        try {
          var xhr = new XMLHttpRequest();
          xhr.open('GET', url, false);
          xhr.responseType = 'arraybuffer';
          xhr.send(null);
          lastStatus = xhr.status | 0;
          if (lastStatus !== 200 && lastStatus !== 206) {
            if (lastStatus === 404) return null;
            continue;
          }
          if (!(xhr.response instanceof ArrayBuffer)) {
            lastErr = 'non-arraybuffer';
            continue;
          }
          var clHdr = xhr.getResponseHeader('Content-Length');
          var arr = new Uint8Array(xhr.response);
          if (clHdr !== null && clHdr !== '') {
            var expected = Number(clHdr);
            if (Number.isFinite(expected) && expected >= 0 && arr.byteLength !== expected) {
              lastErr = 'truncated:' + arr.byteLength + '/' + expected;
              continue;
            }
          }
          return arr;
        } catch (e) {
          lastErr = e && e.name ? String(e.name) : 'xhr-throw';
        }
      }
      if (typeof err === 'function') {
        err('[eh-vfs] pread failed path=' + path + ' off=' + offset + ' len=' + length + ' status=' + lastStatus + (lastErr ? ' err=' + lastErr : ''));
      }
      return null;
    };

    var lowerPath = path.toLowerCase();
    var isReadOnly = lowerPath.startsWith('game:') || lowerPath.startsWith('update:');
    var CHUNK = 1024 * 1024;
    if (isReadOnly && length <= CHUNK) {
      if (!globalThis.__ehVfsChunkCache) globalThis.__ehVfsChunkCache = new Map();
      var cache = globalThis.__ehVfsChunkCache;
      var copied = 0;
      while (copied < length) {
        var curOff = offset + copied;
        var chunkIdx = Math.floor(curOff / CHUNK);
        var chunkBase = chunkIdx * CHUNK;
        var key = lowerPath + '#' + chunkIdx;
        var buf = cache.get(key);
        if (buf) {
          cache.delete(key);
          cache.set(key, buf);
        } else {
          buf = fetchVfsBytes(
            '/eh-vfs/read?path=' +
              encodeURIComponent(path) +
              '&offset=' +
              chunkBase +
              '&length=' +
              CHUNK
          );
          if (!buf) return -1;
          cache.set(key, buf);
          if (cache.size > 16) {
            var oldest = cache.keys().next().value;
            cache.delete(oldest);
          }
        }
        var inChunk = curOff - chunkBase;
        if (inChunk >= buf.byteLength) break;
        var take = Math.min(length - copied, buf.byteLength - inChunk);
        HEAPU8.set(buf.subarray(inChunk, inChunk + take), dst + copied);
        copied += take;
        if (buf.byteLength < CHUNK) break;
      }
      return copied;
    }

    var bytes = fetchVfsBytes(
      '/eh-vfs/read?path=' +
        encodeURIComponent(path) +
        '&offset=' +
        offset +
        '&length=' +
        length
    );
    if (!bytes) return -1;
    var copyLen = Math.min(bytes.byteLength, length);
    HEAPU8.set(bytes.subarray(0, copyLen), dst);
    return copyLen;
  },

  eh_host_vfs_pwrite: function (guestPathPtr, offsetLo, offsetHi, srcPtr, len) {
    var path = UTF8ToString(guestPathPtr);
    var offset, src, length;
    if (typeof offsetLo === 'bigint') {
      offset = Number(offsetLo);
      src = offsetHi >>> 0;
      length = srcPtr >>> 0;
    } else {
      offset = (offsetLo >>> 0) + (offsetHi >>> 0) * 4294967296;
      src = srcPtr >>> 0;
      length = len >>> 0;
    }
    if (!path || length === 0) return 0;
    try {
      var xhr = new XMLHttpRequest();
      var url = '/eh-vfs/write?path=' + encodeURIComponent(path) + '&offset=' + offset;
      xhr.open('POST', url, false);
      var copy = new Uint8Array(length);
      copy.set(HEAPU8.subarray(src, src + length));
      xhr.send(copy);
      return xhr.status === 200 ? length : -1;
    } catch (e) {
      return -1;
    }
  },

  eh_host_vfs_readdir: function (guestDirPtr, wildcardPtr, dstBufPtr, dstCap) {
    var dir = UTF8ToString(guestDirPtr);
    var wc = UTF8ToString(wildcardPtr);
    try {
      var fetchText = function () {
        var xhr = new XMLHttpRequest();
        xhr.open(
          'GET',
          '/eh-vfs/readdir?path=' + encodeURIComponent(dir) + '&wildcard=' + encodeURIComponent(wc),
          false
        );
        xhr.send(null);
        return xhr.status === 200 ? xhr.responseText || '' : null;
      };
      var lookup = globalThis.__ehReadOnlyStat;
      var text = lookup && lookup.readdir ? lookup.readdir(dir, wc, fetchText) : fetchText();
      if (text === null) return -1;
      var enc = new TextEncoder().encode(text);
      var n = Math.min(enc.byteLength, dstCap >>> 0);
      HEAPU8.set(enc.subarray(0, n), dstBufPtr >>> 0);
      return n;
    } catch (e) {
      return -1;
    }
  },

  eh_host_vfs_close: function (fd) {
    if (globalThis.__ehVfsFds) globalThis.__ehVfsFds.delete(fd);
  },

  eh_host_vfs_flush: function (guestPathPtr) {
    var path = UTF8ToString(guestPathPtr);
    try {
      var xhr = new XMLHttpRequest();
      xhr.open('POST', '/eh-vfs/flush?path=' + encodeURIComponent(path), false);
      xhr.send(null);
      return xhr.status === 200 || xhr.status === 204 ? 0 : -1;
    } catch (e) {
      return -1;
    }
  },

  eh_host_vfs_truncate: function (guestPathPtr, sizeLo, sizeHi) {
    var path = UTF8ToString(guestPathPtr);
    var sz = typeof sizeLo === 'bigint' ? Number(sizeLo) : ((sizeLo >>> 0) + (sizeHi >>> 0) * 4294967296);
    try {
      var xhr = new XMLHttpRequest();
      xhr.open('POST', '/eh-vfs/truncate?path=' + encodeURIComponent(path) + '&size=' + sz, false);
      xhr.send(null);
      return xhr.status === 200 || xhr.status === 204 ? 0 : -1;
    } catch (e) {
      return -1;
    }
  },

  eh_host_vfs_delete: function (guestPathPtr, recursive) {
    var path = UTF8ToString(guestPathPtr);
    try {
      var xhr = new XMLHttpRequest();
      xhr.open('POST', '/eh-vfs/delete?path=' + encodeURIComponent(path) + '&recursive=' + (recursive ? 1 : 0), false);
      xhr.send(null);
      return xhr.status === 200 || xhr.status === 204 ? 0 : -1;
    } catch (e) {
      return -1;
    }
  },

  eh_host_vfs_rename: function (oldPathPtr, newPathPtr, replaceExisting) {
    var oldP = UTF8ToString(oldPathPtr);
    var newP = UTF8ToString(newPathPtr);
    try {
      var xhr = new XMLHttpRequest();
      xhr.open(
        'POST',
        '/eh-vfs/rename?from=' + encodeURIComponent(oldP) + '&to=' + encodeURIComponent(newP) + '&replace=' + (replaceExisting ? 1 : 0),
        false
      );
      xhr.send(null);
      return xhr.status === 200 || xhr.status === 204 ? 0 : -1;
    } catch (e) {
      return -1;
    }
  },

  eh_host_gpu_on_pm4_batch: function (wordsPtr, wordCount) {
    if (typeof globalThis.__ehOnPm4Batch === 'function') {
      globalThis.__ehOnPm4Batch(wordsPtr >>> 0, wordCount >>> 0);
    }
  },

  eh_host_gpu_on_swap: function (frontBufVa, width, height, swapLo, swapHi) {
    if (typeof globalThis.__ehOnSwap === 'function') {
      var idx = typeof swapLo === 'bigint' ? Number(swapLo) : (swapLo >>> 0);
      globalThis.__ehOnSwap(frontBufVa >>> 0, width >>> 0, height >>> 0, idx);
    }
  },

  eh_host_audio_submit_frame: function (framePtr, byteLen) {
    if (typeof globalThis.__ehOnAudioFrame === 'function') {
      globalThis.__ehOnAudioFrame(framePtr >>> 0, byteLen >>> 0);
    }
  },
});
