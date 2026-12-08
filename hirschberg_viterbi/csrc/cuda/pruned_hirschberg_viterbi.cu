// Copyright (c) 2026 Lawry Sorenson
// SPDX-License-Identifier: MIT

#include <cmath>
#include <numeric>
#include <cuda/std/utility>

#include "../helpers.h"
#include "helpers.cuh"

using torch::headeronly::ScalarType;
using torch::headeronly::DeviceType;

namespace hirschberg_viterbi {

    struct pruning_bounds {
        int2* rows;
        int duration;

        // Scan lower bounds backward and upper bounds forward in the same buffer.
        __device__ int lower(int time) const { return rows[duration-1-time].x; }
        __device__ int upper(int time) const { return rows[time].y; }
    };

    struct pruning_parameters {
        int n;
        double var_rat;
        double stds;
        int dels;
        int inser;
        double padding;
    };

    __device__ int2 get_bounds_cuda(
        int i, int n, int duration, double var_rat, double stds,
        int num_dels, int num_inser, double padding) {

        int curn = max(1, n-num_dels+num_inser);
        double mean = (double)duration / curn;
        double var = var_rat * mean * mean;

        int left = 0;
        if (num_dels < i-1) {
            int curi = i-num_dels;
            double comb_var = var / (1.0 / curi + 1.0 / (curn-curi));
            double margin = fmax(padding, stds * sqrt(comb_var));
            // maybe just use multiply and add?
            left = ceil(fmax(0.0, __dadd_rn(__dmul_rn(mean, curi), -margin)));
        }

        int right = duration;
        if (num_dels < n-1-i) {
            int curi = i+num_inser;
            double comb_var = var / (1.0 / curi + 1.0 / (curn-curi));
            double margin = fmax(padding, stds * sqrt(comb_var));
            right = fmin((double)duration, __dadd_rn(__dmul_rn(mean, curi), margin));
        }

        return make_int2(left, right);
    }

    __global__ void _initialize_bounds_kernel(int2* rows, int duration, int text_len) {
        int time = blockIdx.x * blockDim.x + threadIdx.x;
        if (time < duration) rows[time] = make_int2(text_len, -1);
    }

    __global__ void _calculate_bounds_kernel(
        int2* rows, int duration, int n, double var_rat, double stds,
        int dels, int inser, double padding) {

        int ci = blockIdx.x * blockDim.x + threadIdx.x;
        if (ci >= n) return;

        int2 bounds = get_bounds_cuda(ci+1, n+1, duration-1, var_rat, stds, dels, inser, padding);
        // this could be a bottleneck
        // maybe consider storing the bounds first and only writing them out if the they differ from the one before them
        // this relies on the bounds change in bounds being monotonic over time
        // i'm leaving it like this for now, because it works and it isn't in the hot loop
        // i'm not sure that reading the preceeding time would be faster
        // maybe at the ends, when a lot of characters reach the first or last one
        atomicMin(&rows[duration-1-bounds.y].x, 2*ci);
        atomicMax(&rows[bounds.x].y, 2*ci+3); // exclusive upper bound
    }

    struct scan_bounds_op {
        __host__ __device__ int2 operator()(int2 a, int2 b) const {
            return make_int2(min_op{}(a.x, b.x), max_op{}(a.y, b.y));
        }
    };

    __global__ void _clip_root_bounds_kernel(pruning_bounds bounds, int n) {
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        if (i >= bounds.duration) return;

        // The lower bound is stored in reverse order, so both entries use i+1 steps.
        int64_t reach = 2LL*(i+1);
        int2 row = bounds.rows[i];
        row.x = cuda::std::max<int64_t>(row.x, 2LL*n-reach);
        row.y = cuda::std::min<int64_t>(row.y, reach+1);
        bounds.rows[i] = row;
    }

    size_t compute_bounds_scan_space(pruning_bounds bounds, cudaStream_t stream) {
        size_t scan_size = 0;
        STD_CUDA_CHECK(cub::DeviceScan::InclusiveScan(
            nullptr, scan_size, bounds.rows, bounds.rows, scan_bounds_op{}, bounds.duration, stream));
        return scan_size;
    }

    void calculate_bounds_cuda(
        pruning_bounds bounds, pruning_parameters params, uint8_t* mem_pool, size_t mem_size,
        cudaStream_t stream) {

        int duration = bounds.duration;
        int n = params.n;
        _initialize_bounds_kernel<<<(duration-1)/256+1, 256, 0, stream>>>(bounds.rows, duration, 2*n+1);
        STD_CUDA_KERNEL_LAUNCH_CHECK();
        _calculate_bounds_kernel<<<(n-1)/256+1, 256, 0, stream>>>(
            bounds.rows, duration, n, params.var_rat, params.stds, params.dels, params.inser, params.padding);
        STD_CUDA_KERNEL_LAUNCH_CHECK();
        STD_CUDA_CHECK(cub::DeviceScan::InclusiveScan(
            mem_pool, mem_size, bounds.rows, bounds.rows, scan_bounds_op{}, duration, stream));
        _clip_root_bounds_kernel<<<(duration-1)/256+1, 256, 0, stream>>>(bounds, n);
        STD_CUDA_KERNEL_LAUNCH_CHECK();
    }

    template<bool single_warp, typename task_t>
    __global__ void _clip_task_bounds_kernel(task_pool<task_t>* pool, pruning_bounds bounds) {
        int threads_per_task = single_warp ? warpSize : blockDim.x;
        int tasks_per_block = blockDim.x / threads_per_task;
        int task_ind = blockIdx.x*tasks_per_block + threadIdx.x/threads_per_task;
        if (task_ind >= pool->num_tasks) return;

        auto& task = pool->data()[task_ind];
        int offset = blockIdx.y*threads_per_task + threadIdx.x%threads_per_task;
        int stride = gridDim.y*threads_per_task;

        // The endpoints are virtual states immediately outside the logit range.
        // Each transition advances by at most two text states.
        for (int64_t frame=(int64_t)task.logits_left+offset; frame<task.logits_right; frame+=stride) {
            int time = frame;
            int left = max(bounds.lower(time), task.text_left);
            int right = min(bounds.upper(time), task.text_right);
            bounds.rows[bounds.duration-1-time].x = cuda::std::max<int64_t>(
                left, task.text_right-1-2LL*(task.logits_right-time));
            bounds.rows[time].y = cuda::std::min<int64_t>(
                right, task.text_left+2LL*(time-task.logits_left+1)+1);
        }
    }

    template<typename task_t>
    void clip_task_bounds(task_pool<task_t>* pool, pruning_bounds bounds, int num_tasks, int logits_width,
                          cudaStream_t stream) {
        constexpr int threads = 128;
        constexpr int warps = threads/32;
        if (logits_width <= 32) {
            _clip_task_bounds_kernel<true><<<(num_tasks-1)/warps+1, threads, 0, stream>>>(pool, bounds);
            STD_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            int blocks_per_task = std::min((logits_width-1)/threads+1, std::max(1, 256/num_tasks));
            _clip_task_bounds_kernel<false><<<dim3(num_tasks, blocks_per_task), threads, 0, stream>>>(pool, bounds);
            STD_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    template<typename scalar_t>
    __device__ void _pruned_initialize_rows(scalar_t* cur_probs, scalar_t* prev_probs) {
        constexpr scalar_t mask_val = -std::numeric_limits<scalar_t>::infinity();
        cur_probs[-2] = cur_probs[-1] = mask_val;
        prev_probs[-2] = prev_probs[-1] = mask_val;
        cur_probs[0] = 0;
        cur_probs[1] = cur_probs[2] = mask_val;
    }

    template<bool record_backedges, typename scalar_t, typename target_t>
    __device__ void _pruned_viterbi_row(
        const alignment_task<scalar_t, target_t>& task, int time,
        scalar_t* cur_probs, const scalar_t* prev_probs,
        int left, int width, int prev_left, int prev_width, int direction,
        int work_ind, int threads_per_task, bool pad_right = true) {

        constexpr scalar_t mask_val = -std::numeric_limits<scalar_t>::infinity();
        int shift = left-prev_left;

        // Limit the row once. Every predecessor in the loop fits within the
        // previous row or its two masked entries on either side.
        int cstart = min(width, max(0, -shift-(direction == -1 ? 2 : 0)));
        int cend = prev_width
                 ? max(cstart, min(width, prev_width-shift+(direction == 1 ? 2 : 0)))
                 : cstart;

        for (int ci=work_ind; ci<cstart; ci+=threads_per_task) cur_probs[ci] = mask_val;
        for (int ci=cend+work_ind; ci<width+(pad_right ? 2 : 0); ci+=threads_per_task) cur_probs[ci] = mask_val;

        auto logits_view = task.logits_ptr + time*task.logits_stride;
        const target_t* text = task.text + left;
        for (int ci=cstart+work_ind; ci<cend; ci+=threads_per_task) {
            auto prev = prev_probs + (ci+shift);
            scalar_t val = prev[0];
            uint8_t back = 0;
            if (prev[-direction] > val) {
                val = prev[-direction];
                if constexpr (record_backedges) back = 1;
            }
            if (prev[-2*direction] > val && text[ci] != text[ci-2*direction]) {
                val = prev[-2*direction];
                if constexpr (record_backedges) back = 2;
            }
            cur_probs[ci] = val == mask_val ? mask_val : val + logits_view[text[ci]];
            if constexpr (record_backedges) {
                // any overhead from recreating this every loop
                bt_full_byte_device backedges{task.max_width, (uint8_t*)task.data1};
                backedges.set(time-task.logits_left, ci, back);
            }
        }
    }

    template<int direction, bool single_warp_align, bool record_backedges, int warp_block_threads = 128,
             typename scalar_t, typename target_t>
    __device__ scalar_t* _pruned_viterbi_pass(
        const alignment_task<scalar_t, target_t>& task, pruning_bounds bounds,
        scalar_t* cur_probs, scalar_t* prev_probs, int first, int end) {

        int prev_left = direction == 1 ? task.text_left : task.text_right-1;
        int prev_width = 1;
        int work_ind = single_warp_align ? threadIdx.x % warpSize : threadIdx.x;
        int threads_per_task = single_warp_align ? warpSize : blockDim.x;
        if (work_ind == 0) _pruned_initialize_rows(cur_probs, prev_probs);
        if constexpr (single_warp_align) __syncwarp();
        else __syncthreads();

        for (int time=first; time!=end; time+=direction) {
            cuda::std::swap(cur_probs, prev_probs);
            int left = bounds.lower(time);
            int width = max(0, bounds.upper(time)-left);
            _pruned_viterbi_row<record_backedges>(
                task, time, cur_probs, prev_probs, left, width, prev_left, prev_width,
                direction, work_ind, threads_per_task);

            if constexpr (single_warp_align) __syncwarp();
            else __syncthreads();
            if constexpr (std::is_same_v<scalar_t, float> && RESCALE_MAX_FREQ!=-1) {
                if (time % RESCALE_MAX_FREQ == 0) {
                    if constexpr (single_warp_align) cuda_rescale_max<scalar_t, warp_block_threads, true>(cur_probs, width);
                    else cuda_rescale_max_dispatch<scalar_t>(cur_probs, width, blockDim.x);
                }
            }
            prev_left = left;
            prev_width = width;
        }
        return cur_probs;
    }

    template<typename scalar_t, typename target_t, bool single_warp_align = false, int warp_block_threads = 128>
    __global__ __launch_bounds__(1024) void _pruned_normal_viterbi_kernel(
        task_pool<alignment_task<scalar_t, target_t>>* pool, pruning_bounds bounds) {

        int threads_per_task = single_warp_align ? warpSize : blockDim.x;
        int tasks_per_block = blockDim.x / threads_per_task;
        int task_ind = blockIdx.x * tasks_per_block + threadIdx.x / threads_per_task;
        int work_ind = threadIdx.x % threads_per_task;
        if (task_ind >= pool->num_tasks) return;

        auto& task = pool->data()[task_ind];
        if (task.logits_left == task.logits_right) return;

        constexpr scalar_t mask_val = -std::numeric_limits<scalar_t>::infinity();
        auto cur_probs = _pruned_viterbi_pass<1, single_warp_align, true, warp_block_threads>(
            task, bounds, task.cur_probs, task.prev_probs, task.logits_left, task.logits_right);
        if (work_ind != 0) return;

        int last = task.logits_right-1;
        int left = bounds.lower(last);
        int right = bounds.upper(last);
        int cur = task.text_right-1;
        scalar_t best = mask_val;

        // The last state must be able to transition to the right endpoint.
        for (int step=0; step<=2; ++step) {
            int state = task.text_right-1-step;
            if (state < left || state >= right) continue;
            if (step == 2 && task.text[state] == task.text[task.text_right-1]) continue;
            if (cur_probs[state-left] > best) {
                best = cur_probs[state-left];
                cur = state;
            }
        }

        bt_full_byte_device backedges{task.max_width, (uint8_t*)task.data1};
        for (int time=task.logits_right; --time >= task.logits_left;) {
            task.ans[time] = cur;
            cur -= backedges.get(time-task.logits_left, cur-bounds.lower(time));
        }
    }

    template<typename scalar_t, typename target_t>
    __global__ __launch_bounds__(1024) void _pruned_hirschberg_viterbi_prework_kernel(
        task_pool<alignment_task<scalar_t, target_t>>* pool, pruning_bounds bounds) {

        int task_ind = blockIdx.x / 2;
        if (task_ind >= pool->num_tasks) return;
        auto& task = pool->data()[task_ind];

        int logits_left = task.logits_left, logits_right = task.logits_right;
        int split = logits_left + (logits_right-logits_left-1)/2;
        if (blockIdx.x % 2 == 0) {
            _pruned_viterbi_pass<1, false, false>(
                task, bounds, task.cur_probs, task.prev_probs, logits_left, split+1);
        } else {
            _pruned_viterbi_pass<-1, false, false>(
                task, bounds, (scalar_t*)task.data1, (scalar_t*)task.data2, logits_right-1, split-1);
        }
    }

    template<typename scalar_t, typename target_t>
    __global__ void _pruned_segmented_initialization_kernel(
        task_pool<alignment_task<scalar_t, target_t>>* pool) {

        auto& task = pool->data()[blockIdx.x];

        // Initialize the virtual endpoint row and the padding of the rolling rows.
        if (blockIdx.y == 0) {
            _pruned_initialize_rows(task.cur_probs, task.prev_probs);
        } else {
            _pruned_initialize_rows((scalar_t*)task.data1, (scalar_t*)task.data2);
        }
    }

    template<typename scalar_t, typename target_t, int steps_per_call, int max_assign_per_block, bool bounded_grid>
    __global__ void _pruned_segmented_advance_kernel(
        task_pool<alignment_task<scalar_t, target_t>>* pool, pruning_bounds bounds, int past_steps) {

        auto& task = pool->data()[blockIdx.x];

        bool forward = blockIdx.y == 0;
        int direction = forward ? 1 : -1;
        int logits_left = task.logits_left, logits_right = task.logits_right;
        int split = logits_left + (logits_right-logits_left-1)/2;
        int first = forward ? logits_left+past_steps : logits_right-1-past_steps;
        int num_steps = min(int{steps_per_call}, (split-first)*direction+1);
        if (num_steps <= 0) return;

        int last = first + (num_steps-1)*direction;
        int last_left = bounds.lower(last);
        int last_right = bounds.upper(last);
        if (last_left >= last_right) return;

        int threads_per_split = blockDim.x;
        int num_splits = gridDim.z;
        int num_chunks = (last_right-last_left+threads_per_split-1) / threads_per_split;
        int chunks_per_split = (num_chunks+num_splits-1) / num_splits;
        int offset_per_split = threads_per_split * chunks_per_split;
        if constexpr (bounded_grid) offset_per_split = min(offset_per_split, int{max_assign_per_block});
        int start = last_left + blockIdx.z*offset_per_split;
        if (start >= last_right) return;

        constexpr int buffer_size = max_assign_per_block + 2*(steps_per_call-1) + 4;
        __shared__ scalar_t buf1[buffer_size];
        __shared__ scalar_t buf2[buffer_size];

        constexpr scalar_t mask_val = -std::numeric_limits<scalar_t>::infinity();
        if (threadIdx.x < 2) {
            buf1[threadIdx.x] = mask_val;
            buf2[threadIdx.x] = mask_val;
        }

        scalar_t* input = forward ? task.cur_probs : (scalar_t*)task.data1;
        scalar_t* result = forward ? task.prev_probs : (scalar_t*)task.data2;
        if (past_steps / steps_per_call % 2 != 0) cuda::std::swap(input, result);

        int input_left = forward ? task.text_left : task.text_right-1;
        int input_width = 1;
        if (past_steps) {
            int time = first-direction;
            input_left = bounds.lower(time);
            input_width = max(0, bounds.upper(time)-input_left);
        }

        int stride = num_splits * offset_per_split;
        for (; start<last_right; start+=stride) {
            int end = min(last_right, start+offset_per_split);
            scalar_t* prev_probs = input;
            int prev_left = input_left;
            int prev_width = input_width;

            for (int step=0, time=first; step<num_steps; ++step, time+=direction) {
                // Each earlier row covers the states that can reach this segment's final row.
                int extra = 2*(num_steps-1-step);
                int left = max(bounds.lower(time), start-(forward ? extra : 0));
                int right = min(bounds.upper(time), end+(forward ? 0 : extra));
                int width = max(0, right-left);
                bool final_step = step == num_steps-1;
                scalar_t* cur_probs = final_step ? result + (left-last_left) : (step%2 == 0 ? buf1 : buf2) + 2;
                // Only the last segment owns the right padding of the global row.
                bool pad_right = !final_step || end == last_right;
                _pruned_viterbi_row<false>(
                    task, time, cur_probs, prev_probs, left, width, prev_left, prev_width,
                    direction, threadIdx.x, threads_per_split, pad_right);

                __syncthreads();
                prev_probs = cur_probs;
                prev_left = left;
                prev_width = width;
            }
            if constexpr (!bounded_grid) break;
        }
    }

    template<typename scalar_t, typename target_t, int steps_per_call>
    __global__ __launch_bounds__(1024) void _pruned_rescale_max_for_segmented(
        task_pool<alignment_task<scalar_t, target_t>>* pool, pruning_bounds bounds, int past_steps) {

        auto& task = pool->data()[blockIdx.x];

        bool forward = blockIdx.y == 0;
        int logits_left = task.logits_left, logits_right = task.logits_right;
        int split = logits_left + (logits_right-logits_left-1)/2;
        int time = forward ? logits_left+past_steps-1 : logits_right-past_steps;
        if (forward ? time > split : time < split) return;

        bool parity = past_steps / steps_per_call % 2 == 0;
        scalar_t* probs = forward ? (parity ? task.cur_probs : task.prev_probs)
                                 : (scalar_t*)(parity ? task.data1 : task.data2);
        cuda_rescale_max<scalar_t, 1024, false>(probs, max(0, bounds.upper(time)-bounds.lower(time)));
    }

    template<typename scalar_t, typename target_t, hirschberg_launch_config config>
    void _pruned_segmented_hirschberg_viterbi_prework(
        task_pool<alignment_task<scalar_t, target_t>>* pool, pruning_bounds bounds,
        int num_tasks, int max_time_width, int num_sms, int max_text_width, cudaStream_t stream) {

        int num_blocks = std::min(num_sms / std::gcd(num_sms, 2*num_tasks), 4*num_sms / (2*num_tasks));
        num_blocks = std::max(1, num_blocks);
        static_assert(config.max_assign_per_block % config.segment_threads == 0);
        int max_steps = (max_time_width+2)>>1;
        int min_chunks = (std::min<int64_t>(max_text_width, 2LL*max_time_width+3) + config.max_assign_per_block-1)
                         / config.max_assign_per_block;
        int split_blocks = min_chunks + (num_blocks - min_chunks%num_blocks)%num_blocks;
        // Each block can advance multiple tiles when the transcript is wide.
        if constexpr (config.grid_waves > 0) split_blocks = std::min(split_blocks, config.grid_waves*num_blocks);

        _pruned_segmented_initialization_kernel<scalar_t, target_t><<<dim3(num_tasks, 2), 1, 0, stream>>>(pool);
        STD_CUDA_KERNEL_LAUNCH_CHECK();

        for (int step=0; step<max_steps;) {
            _pruned_segmented_advance_kernel<
                scalar_t, target_t, config.steps_per_call, config.max_assign_per_block, (config.grid_waves > 0)>
                <<<dim3(num_tasks, 2, split_blocks), config.segment_threads, 0, stream>>>(pool, bounds, step);
            STD_CUDA_KERNEL_LAUNCH_CHECK();
            step += config.steps_per_call;

            if constexpr (std::is_same_v<scalar_t, float> && RESCALE_MAX_FREQ!=-1) {
                if (step % RESCALE_MAX_FREQ < config.steps_per_call) {
                    _pruned_rescale_max_for_segmented<scalar_t, target_t, config.steps_per_call>
                        <<<dim3(num_tasks, 2), 1024, 0, stream>>>(pool, bounds, step);
                    STD_CUDA_KERNEL_LAUNCH_CHECK();
                }
            }
        }
    }

    template<typename scalar_t, typename target_t, int parity_steps, int num_threads>
    __global__ __launch_bounds__(1024) void _pruned_hirschberg_viterbi_postwork_kernel(
        task_pool<alignment_task<scalar_t, target_t>>* in_pool,
        task_pool<alignment_task<scalar_t, target_t>>* out_pool, pruning_bounds bounds) {

        int task_ind = blockIdx.x;
        if (task_ind >= in_pool->num_tasks) return;

        auto& task = in_pool->data()[task_ind];
        int text_left = task.text_left, text_right = task.text_right;
        int logits_left = task.logits_left, logits_right = task.logits_right;
        int split = logits_left + (logits_right-logits_left-1)/2;

        constexpr scalar_t mask_val = -std::numeric_limits<scalar_t>::infinity();
        using psi = cuda::std::pair<scalar_t, int>;
        int left = bounds.lower(split);
        int right = bounds.upper(split);
        auto logits_view = task.logits_ptr + split*task.logits_stride;
        auto cur_left_probs = (split+1-logits_left+parity_steps-1)/parity_steps%2 == 0 ? task.cur_probs : task.prev_probs;
        auto cur_right_probs = (scalar_t*)((logits_right-split+parity_steps-1)/parity_steps%2 == 0 ? task.data1 : task.data2);
        psi local{mask_val, -left};
        for (int ci=threadIdx.x; ci<right-left; ci+=blockDim.x) {
            if (cur_left_probs[ci] == mask_val || cur_right_probs[ci] == mask_val) continue;
            scalar_t cur = cur_left_probs[ci] + cur_right_probs[ci] - logits_view[task.text[left+ci]];
            // On ties, choose the first state as in the CPU split.
            local = max_op{}(local, {cur, -(left+ci)});
        }

        using BlockReduceT = cub::BlockReduce<psi, num_threads>;
        __shared__ typename BlockReduceT::TempStorage temp_storage;
        psi block_max = BlockReduceT(temp_storage).Reduce(local, max_op{});

        if (threadIdx.x == 0) {
            if (task_ind == 0) out_pool->num_tasks = 2*in_pool->num_tasks;

            int pivot = -block_max.second;
            task.ans[split] = pivot;

            out_pool->data()[2*task_ind] = {
                .logits_ptr = task.logits_ptr,
                .logits_stride = task.logits_stride,
                .text = task.text,
                .ans = task.ans,
                .logits_left = logits_left,
                .logits_right = split,
                .text_left = text_left,
                .text_right = pivot+1,
                .max_width = pivot+1-text_left,
            };

            out_pool->data()[2*task_ind+1] = {
                .logits_ptr = task.logits_ptr,
                .logits_stride = task.logits_stride,
                .text = task.text,
                .ans = task.ans,
                .logits_left = split+1,
                .logits_right = logits_right,
                .text_left = pivot,
                .text_right = text_right,
                .max_width = text_right-pivot,
            };
        }
    }

    template<typename scalar_t, typename target_t>
    void _pruned_normal_viterbi_helper(
        const Tensor& logits, target_t* text, target_t* ans,
        int logits_right, int text_right, pruning_bounds bounds, pruning_parameters params, cudaStream_t stream) {

        using task_t = alignment_task<scalar_t, target_t>;
        using pool_t = task_pool<task_t>;

        int max_width = text_right;
        size_t step = ((size_t)max_width+4) * sizeof(scalar_t);
        size_t mem_needed = 2*sizeof(task_t) + 2*step + bt_full_byte_device::needed_size(logits_right, max_width);
        mem_needed = std::max(mem_needed, compute_bounds_scan_space(bounds, stream));
        auto device_holder = make_cuda_unique<uint8_t>(mem_needed);
        calculate_bounds_cuda(bounds, params, device_holder.get(), mem_needed, stream);

        auto* pool = (pool_t*)device_holder.get();
        auto* data = device_holder.get() + 2*sizeof(task_t);

        pool_t seed_pool{.num_tasks = 1, .capacity = 1};
        task_t task{
            .logits_ptr = logits.const_data_ptr<scalar_t>(),
            .logits_stride = logits.stride(0),
            .text = text,
            .ans = ans,
            .logits_left = 0,
            .logits_right = logits_right,
            .text_left = 0,
            .text_right = text_right,
            .max_width = max_width,
            .cur_probs = (scalar_t*)data + 2,
            .prev_probs = (scalar_t*)(data + step) + 2,
            .data1 = data + 2*step,
            .data2 = nullptr,
        };

        stream_event_scope_sync last_copy(stream);

        copy_cuda(pool, &seed_pool, cudaMemcpyHostToDevice, stream, false);
        copy_cuda(pool->data(), &task, cudaMemcpyHostToDevice, stream, false);

        last_copy.record();

        int num_threads = clamp((max_width + 31)&~int{31}, 32, 1024);
        _pruned_normal_viterbi_kernel<scalar_t, target_t><<<1, num_threads, 0, stream>>>(pool, bounds);
        STD_CUDA_KERNEL_LAUNCH_CHECK();
    }

    template<typename scalar_t, typename target_t>
    void _pruned_hirschberg_helper(
        const Tensor& logits, target_t* text, target_t* ans,
        int logits_right, int text_right, pruning_bounds bounds, pruning_parameters params, cudaStream_t stream) {

        using task_t = alignment_task<scalar_t, target_t>;
        using pool_t = task_pool<task_t>;
        using backtrack_t = bt_full_byte_device;

        int device_index = logits.get_device_index();
        int num_sms, compute_major, compute_minor;
        STD_CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_index));
        STD_CUDA_CHECK(cudaDeviceGetAttribute(&compute_major, cudaDevAttrComputeCapabilityMajor, device_index));
        STD_CUDA_CHECK(cudaDeviceGetAttribute(&compute_minor, cudaDevAttrComputeCapabilityMinor, device_index));
        int max_tasks = compute_max_tasks(logits_right);
        size_t mem_per_task_pool = ((size_t)max_tasks+1) * sizeof(task_t);
        // One state of overlap between tasks and two padding entries on each side.
        size_t mem_per_text_cut = ((size_t)text_right + 5*(size_t)max_tasks) * sizeof(scalar_t);
        // A leaf can move two states per frame and two to its right endpoint.
        size_t backtrack_size = backtrack_t::needed_size(logits_right, 2*(14+1)+1);
        size_t branching_tasks = 128*(size_t)max_tasks + std::max(mem_per_text_cut*4, mem_per_text_cut*2 + backtrack_size);
        branching_tasks = std::max(branching_tasks, compute_reshard_memory_space<task_t, alignment_type::viterbi, backtrack_t>(max_tasks, stream));
        branching_tasks = std::max(branching_tasks, compute_reshard_memory_space<task_t, alignment_type::hirschberg_viterbi>(max_tasks, stream));
        branching_tasks = std::max(branching_tasks, compute_bounds_scan_space(bounds, stream));

        auto device_holder = make_cuda_unique<uint8_t>(3*mem_per_task_pool + 128 + branching_tasks);
        auto* data = device_holder.get();
        auto* cur_pool = (pool_t*)data;
        auto* next_pool = (pool_t*)(data + mem_per_task_pool);
        auto* basecase_pool = (pool_t*)(data + 2*mem_per_task_pool);
        data += 3*mem_per_task_pool;
        align_up_address(data);

        calculate_bounds_cuda(bounds, params, data, branching_tasks, stream);

        pool_t seed_pool{.num_tasks = 1, .capacity = max_tasks};
        task_t task{
            .logits_ptr = logits.const_data_ptr<scalar_t>(),
            .logits_stride = logits.stride(0),
            .text = text,
            .ans = ans,
            .logits_left = 0,
            .logits_right = logits_right,
            .text_left = 0,
            .text_right = text_right,
            .max_width = text_right,
        };

        int num_tasks = 1, end_tasks = 0, next_tasks = 0;

        stream_event_scope_sync last_copy(stream);

        copy_cuda(cur_pool, &seed_pool, cudaMemcpyHostToDevice, stream, false);
        copy_cuda(cur_pool->data(), &task, cudaMemcpyHostToDevice, stream, false);
        last_copy.record();

        auto launch = [&]<hirschberg_launch_config config>() {
            for (int width=logits_right; num_tasks && width>14; width>>=1) {
                clip_task_bounds(cur_pool, bounds, num_tasks, width, stream);
                reshard_memory<task_t, alignment_type::hirschberg_viterbi>(cur_pool, data, branching_tasks, stream, num_tasks, true);
                if (config.crossover*num_tasks < num_sms && width >= config.min_segment_width) {
                    _pruned_segmented_hirschberg_viterbi_prework<scalar_t, target_t, config>(
                        cur_pool, bounds, num_tasks, width, num_sms, text_right, stream);
                    _pruned_hirschberg_viterbi_postwork_kernel<scalar_t, target_t, config.steps_per_call, config.postwork_threads>
                        <<<num_tasks, config.postwork_threads, 0, stream>>>(cur_pool, next_pool, bounds);
                    STD_CUDA_KERNEL_LAUNCH_CHECK();
                } else {
                    int prework_threads = width <= 1024 ? config.short_prework_threads : 1024;
                    _pruned_hirschberg_viterbi_prework_kernel<scalar_t, target_t>
                        <<<2*num_tasks, prework_threads, 0, stream>>>(cur_pool, bounds);
                    STD_CUDA_KERNEL_LAUNCH_CHECK();
                    _pruned_hirschberg_viterbi_postwork_kernel<scalar_t, target_t, 1, config.postwork_threads>
                        <<<num_tasks, config.postwork_threads, 0, stream>>>(cur_pool, next_pool, bounds);
                    STD_CUDA_KERNEL_LAUNCH_CHECK();
                }
                num_tasks *= 2;

                if (width < 128 && max_tasks > 10*num_sms) {
                    last_copy.synchronize();
                    next_tasks = 0;
                    filter_basecases(next_pool, num_tasks, cur_pool, next_tasks, basecase_pool, end_tasks, stream);
                    last_copy.record();
                    num_tasks = next_tasks;
                }
                else swap(cur_pool, next_pool);
            }

            // hmm, both might have work now

            if (num_tasks == 0) {
                num_tasks = end_tasks;
                swap(cur_pool, basecase_pool);
            }

            clip_task_bounds(cur_pool, bounds, num_tasks, logits_right/num_tasks, stream);
            reshard_memory<task_t, alignment_type::viterbi, backtrack_t>(cur_pool, data, branching_tasks, stream, num_tasks, true);
            constexpr int tasks_per_block = config.leaf_threads/32;
            int num_blocks = (num_tasks+tasks_per_block-1) / tasks_per_block;
            _pruned_normal_viterbi_kernel<scalar_t, target_t, true, config.leaf_threads>
                <<<num_blocks, config.leaf_threads, 0, stream>>>(cur_pool, bounds);
            STD_CUDA_KERNEL_LAUNCH_CHECK();
        };

        switch (compute_major*10+compute_minor) {
        case 60: // P100
            launch.template operator()<hirschberg_launch_config{
                .steps_per_call = 64, .grid_waves = 4, .crossover = 1}>();
            break;
        case 80: // A100
            launch.template operator()<hirschberg_launch_config{
                .steps_per_call = 64, .grid_waves = 4, .min_segment_width = 512}>();
            break;
        case 90: // H100
            launch.template operator()<hirschberg_launch_config{
                .steps_per_call = 64, .max_assign_per_block = 1024, .segment_threads = 256,
                .postwork_threads = 256, .short_prework_threads = 512, .leaf_threads = 256,
                .grid_waves = 4, .crossover = 4, .min_segment_width = 128}>();
            break;
        case 100: // B200
            launch.template operator()<hirschberg_launch_config{
                .steps_per_call = 64, .max_assign_per_block = 1024, .segment_threads = 256,
                .postwork_threads = 256, .short_prework_threads = 512, .leaf_threads = 256,
                .grid_waves = 4, .crossover = 1}>();
            break;
        default:
            launch.template operator()<hirschberg_launch_config{
                .postwork_threads = 1024, .short_prework_threads = 1024}>();
            break;
        }
    }

    template<alignment_type type>
    Tensor pruned_viterbi_cuda_impl(
        const Tensor& log_probs, const Tensor& targets, int32_t blank,
        double var_rat, double confidence, double accuracy,
        double precision, double recall, double silence, double padding) {

        pruning_check(var_rat, confidence, accuracy, precision, recall, silence, padding);

        const torch::stable::accelerator::DeviceGuard device_guard(log_probs.get_device_index());
        auto [text_holder, text_len, cont_log_probs, ans] =
            common_setup<DeviceType::CUDA, int32_t>(log_probs, targets, blank);
        const auto stream = get_torch_cuda_stream(log_probs.get_device_index());

        int duration = cont_log_probs.size(0);
        int n = targets.size(0);
        if (precision == -1) precision = accuracy;
        if (recall == -1) recall = accuracy;
        recall -= silence;
        pruning_parameters params{
            .n = n,
            .var_rat = var_rat,
            .stds = sqrt(2) * xsf::cephes::erfcinv((1-confidence) / n),
            .dels = (int)ceil(n * (1-precision)),
            .inser = (int)ceil(n * precision * (1 / recall-1)),
            .padding = padding,
        };

        auto rows = make_cuda_unique<int2>(duration);

        auto text = text_holder.mutable_data_ptr<int32_t>()+2;
        pruning_bounds bounds{rows.get(), duration};
        auto run = [&]<typename scalar_t>() {
            if constexpr (type == alignment_type::viterbi) {
                _pruned_normal_viterbi_helper<scalar_t, int32_t>(
                    cont_log_probs, text, ans.mutable_data_ptr<int32_t>(), duration, text_len, bounds, params, stream);
            } else {
                _pruned_hirschberg_helper<scalar_t, int32_t>(
                    cont_log_probs, text, ans.mutable_data_ptr<int32_t>(), duration, text_len, bounds, params, stream);
            }
        };

        if (log_probs.scalar_type() == ScalarType::Double) {
            run.template operator()<double>();
        } else {
            run.template operator()<float>();
        }

        return ans;
    }

    Tensor pruned_viterbi_cuda(
        const Tensor& log_probs,
        const Tensor& targets,
        const int32_t blank = 0,
        const double var_rat = 3.7,
        const double confidence = 0.99,
        const double accuracy = 0.97,
        const double precision = -1.0,
        const double recall = -1.0,
        const double silence = 0.03,
        const double padding = 375.0) {
        return pruned_viterbi_cuda_impl<alignment_type::viterbi>(
            log_probs, targets, blank, var_rat, confidence, accuracy, precision, recall, silence, padding);
    }

    Tensor pruned_hirschberg_viterbi_cuda(
        const Tensor& log_probs,
        const Tensor& targets,
        const int32_t blank = 0,
        const double var_rat = 3.7,
        const double confidence = 0.99,
        const double accuracy = 0.97,
        const double precision = -1.0,
        const double recall = -1.0,
        const double silence = 0.03,
        const double padding = 375.0,
        const int64_t /*soft_mem_limit*/ = 1000LL) {
        return pruned_viterbi_cuda_impl<alignment_type::hirschberg_viterbi>(
            log_probs, targets, blank, var_rat, confidence, accuracy, precision, recall, silence, padding);
    }

    STABLE_TORCH_LIBRARY_IMPL(hirschberg_viterbi, CUDA, m) {
        m.impl("pruned_viterbi", TORCH_BOX(&pruned_viterbi_cuda));
        m.impl("pruned_hirschberg_viterbi", TORCH_BOX(&pruned_hirschberg_viterbi_cuda));
    }

}
