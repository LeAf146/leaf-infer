#include "kv_cache_group.h"

#include <array>
#include <iostream>
#include <stdexcept>

int main() {
    using namespace leaf;
    KVCacheContiguous cache(2, 2, 3, 2, 17, DType::F32, 16);
    if (cache.layer(0).block_size() != 16) return 1;
    cache.prepare_sequence(7, 17);
    if (cache.layer(0).num_blocks(7) != 0) return 1;
    const std::int64_t in_shape[]{3,2,3}, out_shape[]{3,2,3};
    std::array<float,18> k0{},v0{},k1{},v1{},ko{},vo{};
    for (std::size_t i=0;i<18;++i) { k0[i]=100+i; v0[i]=200+i; k1[i]=300+i; v1[i]=400+i; }
    const Tensor tk0{k0.data(),DType::F32,in_shape,{}}, tv0{v0.data(),DType::F32,in_shape,{}};
    const Tensor tk1{k1.data(),DType::F32,in_shape,{}}, tv1{v1.data(),DType::F32,in_shape,{}};
    try { cache.layer(0).append(7,1,tk0,tv0); return 1; }
    catch (const std::invalid_argument&) {}
    cache.layer(0).append(7,0,tk0,tv0);
    if (cache.layer(0).num_blocks(7) != 1) return 1;
    cache.layer(1).append(7,0,tk1,tv1);
    Tensor tko{ko.data(),DType::F32,out_shape,{}}, tvo{vo.data(),DType::F32,out_shape,{}};
    cache.layer(0).gather(7,3,tko,tvo);
    if (ko != k0 || vo != v0) return 1;
    cache.layer(1).gather(7,3,tko,tvo);
    if (ko != k1 || vo != v1) return 1;
    try { cache.layer(0).gather(7,4,tko,tvo); return 1; }
    catch (const std::invalid_argument&) {}

    const std::int64_t one_shape[]{1,2,3};
    const Tensor one_k{k0.data(),DType::F32,one_shape,{}}, one_v{v0.data(),DType::F32,one_shape,{}};
    cache.layer(0).append(7,3,one_k,one_v);
    if (cache.layer(0).num_blocks(7) != 1) return 1;
    cache.layer(0).append(7,4,one_k,one_v);
    if (cache.layer(0).num_blocks(7) != 1) return 1;
    std::array<float,72> tail_k{},tail_v{};
    const std::int64_t tail_shape[]{12,2,3};
    const Tensor tk_tail{tail_k.data(),DType::F32,tail_shape,{}}, tv_tail{tail_v.data(),DType::F32,tail_shape,{}};
    cache.layer(0).append(7,5,tk_tail,tv_tail);
    if (cache.layer(0).num_blocks(7) != 2) return 1;
    try { cache.layer(0).append(7,17,one_k,one_v); return 1; }
    catch (const std::length_error&) {}
    try { cache.prepare_sequence(7,4); return 1; }
    catch (const std::invalid_argument&) {}
    cache.prepare_sequence(8,17);
    try { cache.prepare_sequence(9,1); return 1; }
    catch (const std::length_error&) {}
    try { (void)cache.layer(2); return 1; }
    catch (const std::out_of_range&) {}
    try { cache.layer(0).retain_blocks(std::array<BlockId,1>{1}); return 1; }
    catch (const std::logic_error&) {}
    cache.release_sequence(7);
    cache.prepare_sequence(9,8);
    if (cache.layer(0).num_blocks(9) != 0) return 1;
    try { cache.release_sequence(99); return 1; }
    catch (const std::out_of_range&) {}
}
