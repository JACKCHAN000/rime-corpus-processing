// Dump every key of a librime-octagram .gram file as UTF-8 text:  key <TAB> int(log(value) * 10000)
// Build: g++ -O2 -std=c++17 -o dump_gram dump_gram.cc      Usage: dump_gram model.gram out.tsv
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const uint32_t* units;
static size_t num_units;
static long keys = 0, bad = 0;
static FILE* out;

static void put(std::string& o, uint32_t c) {
  if (c < 0x80) {
    o += char(c);
  } else if (c < 0x800) {
    o += char(0xC0 | c >> 6);
    o += char(0x80 | (c & 63));
  } else if (c < 0x10000) {
    o += char(0xE0 | c >> 12);
    o += char(0x80 | ((c >> 6) & 63));
    o += char(0x80 | (c & 63));
  } else {
    o += char(0xF0 | c >> 18);
    o += char(0x80 | ((c >> 12) & 63));
    o += char(0x80 | ((c >> 6) & 63));
    o += char(0x80 | (c & 63));
  }
}

// Inverse of octagram's gram_encoding: ASCII as is; U+4000-9FFF as (high byte + 0x40, low byte);
// 0xE1 marks a zero low byte; 0xE0|n is followed by n groups of 7 bits holding code point << 3.
static bool decode(const std::string& k, std::string& o) {
  for (size_t i = 0; i < k.size();) {
    unsigned char b = k[i];
    if (b < 0x80) {
      put(o, b);
      i++;
    } else if ((b & 0xF0) == 0xE0) {
      size_t n = b & 15;
      if (i + n >= k.size()) return false;
      if (n == 1) {
        put(o, (uint32_t((unsigned char)k[i + 1]) - 0x40) << 8);
        i += 2;
        continue;
      }
      uint32_t u = 0;
      for (size_t j = 1; j <= n; j++) u = u << 7 | ((unsigned char)k[i + j] & 0x7F);
      put(o, u >> 3);
      i += n + 1;
    } else {
      if (i + 1 >= k.size()) return false;
      put(o, (uint32_t(b) - 0x40) << 8 | (unsigned char)k[i + 1]);
      i += 2;
    }
  }
  return true;
}

// Depth-first walk over the darts-clone double array
static void walk(size_t id, std::string& k) {
  uint32_t u = units[id];
  size_t base = id ^ (size_t(u >> 10) << ((u & (1U << 9)) >> 6));
  if ((u >> 8) & 1) {
    std::string o;
    if (decode(k, o))
      fprintf(out, "%s\t%u\n", o.c_str(), units[base] & 0x7fffffff);
    else
      bad++;
    keys++;
  }
  for (uint32_t c = 1; c < 256; c++) {
    size_t t = base ^ c;
    if (t < num_units && (units[t] & ((1U << 31) | 0xFF)) == c) {
      k.push_back(char(c));
      walk(t, k);
      k.pop_back();
    }
  }
}

int main(int argc, char** argv) {
  if (argc != 3) return fprintf(stderr, "usage: %s model.gram out.tsv\n", argv[0]), 2;
  FILE* f = fopen(argv[1], "rb");
  if (!f) return perror(argv[1]), 1;
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  rewind(f);
  std::vector<char> data(size);
  if (size < 44 || fread(data.data(), 1, size, f) != size_t(size)) return fprintf(stderr, "read error\n"), 1;
  fclose(f);
  uint32_t n;
  int32_t offset;
  memcpy(&n, &data[36], 4);
  memcpy(&offset, &data[40], 4);
  units = reinterpret_cast<const uint32_t*>(data.data() + 40 + offset);
  num_units = n;
  if (!(out = fopen(argv[2], "w"))) return perror(argv[2]), 1;
  std::string k;
  walk(0, k);
  fclose(out);
  fprintf(stderr, "%ld keys, %ld undecodable\n", keys, bad);
  return bad != 0;
}
