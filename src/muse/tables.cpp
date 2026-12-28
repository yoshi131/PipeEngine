#include "nc_iq_tables.hpp"
namespace strata::nemochonk::iq {
#define HOST(t,n) extern const t* const g_host_##n=n
HOST(uint64_t,iq1s_grid);
HOST(uint64_t,iq2xxs_grid);
HOST(uint64_t,iq2xs_grid);
HOST(uint64_t,iq2s_grid);
HOST(uint32_t,iq3xxs_grid);
HOST(uint32_t,iq3s_grid);
HOST(int8_t,kvalues_iq4nl);
HOST(int8_t,kvalues_mxfp4x2);
HOST(uint8_t,ksigns_iq2xs);
HOST(uint8_t,kmask_iq2xs);
}
