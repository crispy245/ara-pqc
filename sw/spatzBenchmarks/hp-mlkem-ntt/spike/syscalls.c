// newlib syscalls over spike's HTIF (tohost/fromhost). No proxy kernel needed.
#include <errno.h>
#include <stdint.h>
#include <sys/stat.h>

volatile uint64_t tohost __attribute__((section(".tohost"), aligned(64)));
volatile uint64_t fromhost __attribute__((section(".tohost"), aligned(64)));

static uint64_t htif_syscall(uint64_t n, uint64_t a0, uint64_t a1,
                             uint64_t a2) {
  static volatile uint64_t magic[8] __attribute__((aligned(64)));
  magic[0] = n;
  magic[1] = a0;
  magic[2] = a1;
  magic[3] = a2;
  tohost = (uintptr_t)magic;
  while (fromhost == 0)
    ;
  fromhost = 0;
  return magic[0];
}

void _exit(int code) {
  tohost = ((uint64_t)code << 1) | 1;
  for (;;)
    ;
}

int _write(int fd, const void *buf, int len) {
  return (int)htif_syscall(64 /* sys_write */, fd, (uintptr_t)buf, len);
}

void *_sbrk(int incr) {
  extern char _end[], _heap_end[];
  static char *brk = _end;
  if (brk + incr > _heap_end) {
    errno = ENOMEM;
    return (void *)-1;
  }
  char *old = brk;
  brk += incr;
  return old;
}

int _close(int fd) { (void)fd; return -1; }
int _read(int fd, void *b, int n) { (void)fd; (void)b; (void)n; return 0; }
int _lseek(int fd, int o, int w) { (void)fd; (void)o; (void)w; return 0; }
int _isatty(int fd) { (void)fd; return 1; }
int _fstat(int fd, struct stat *st) { (void)fd; st->st_mode = S_IFCHR; return 0; }
int _getpid(void) { return 1; }
int _kill(int p, int s) { (void)p; (void)s; errno = EINVAL; return -1; }
