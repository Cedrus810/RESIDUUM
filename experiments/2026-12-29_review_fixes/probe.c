/* The counterexample of the review through the public interface: A = 129 x 2 of ones but for
 * A(128, 1) = 2^-70, B = [0; 1] prepared. C(128) must be 2^-70. C++-free, so that it runs with the
 * library from before the fix as well. */
#include <cuda_runtime_api.h>
#include <residuum/blas.h>
#include <stdio.h>
#include <string.h>
#define OK(x) do { int r = (int)(x); if (r) return printf("line %d: rc=%d\n", __LINE__, r), 1; } while (0)
int main(void) {
  static double a[258], c[129];
  const double b[2] = {0, 1}, one = 1, zero = 0;
  double *A, *B, *C;
  residuum_handle h;
  residuum_prepared p;
  for (int i = 0; i < 258; ++i)
    a[i] = i == 257 ? 0x1p-70 : 1;
  OK(residuum_create(&h, 0));
  OK(cudaMalloc((void **)&A, sizeof a));
  OK(cudaMalloc((void **)&B, sizeof b));
  OK(cudaMalloc((void **)&C, sizeof c));
  OK(cudaMemcpy(A, a, sizeof a, cudaMemcpyHostToDevice));
  OK(cudaMemcpy(B, b, sizeof b, cudaMemcpyHostToDevice));
  OK(residuum_prepare(h, RESIDUUM_ROLE_B, RESIDUUM_OP_N, 2, 1, B, 2, &p));
  for (int prepared = 0; prepared < 2; ++prepared) {
    residuum_plan_info i;
    struct { residuum_diagnostics d; char room[64]; } g; /* a newer library may know more fields */
    memset(&g, 0, sizeof g);
    i.struct_size = sizeof i, g.d.struct_size = sizeof g.d;
    OK(residuum_dgemm_prepared(h, RESIDUUM_OP_N, RESIDUUM_OP_N, 129, 1, 2, &one, NULL, A, 129,
                               prepared ? p : NULL, B, 2, &zero, C, 129));
    OK(residuum_get_plan_info(h, &i));
    OK(residuum_get_diagnostics(h, &g.d));
    OK(cudaMemcpy(c, C, sizeof c, cudaMemcpyDeviceToHost));
    printf("%s: C(128) = %a, moduli %d, bits_a %d, contract_proved %d\n", prepared ? "B prepared" : "plain     ",
           c[128], i.moduli, i.bits_a, g.d.contract_proved);
  }
  OK(residuum_release(h, p));
  return residuum_destroy(h);
}
