// Copyright (c) 2026 Lawry Sorenson
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <type_traits>

#include <Python.h>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/macros/Macros.h>

#include "helpers.h"
#include "hirschberg_viterbi.h"

using torch::stable::Tensor;
using torch::headeronly::ScalarType;
using torch::headeronly::DeviceType;

namespace hirschberg_viterbi {

    struct text_window {
        int left;
        int right;
    };

    inline text_window reachable_window(int time, int logits_left, int logits_right, int width) {
        // Each transition from a virtual endpoint advances by at most two states.
        int left = std::max<int64_t>(0, width-1-2LL*(logits_right-time));
        int right = std::min<int64_t>(width, 2LL*(time-logits_left+1)+1);
        return {left, right};
    }

    template<typename scalar_t>
    inline void mask_row_padding(scalar_t* row, int left, int right, scalar_t mask_val) {
        // Moving windows can leave old scores just outside the current row.
        row[left-2] = row[left-1] = row[right] = row[right+1] = mask_val;
    }

    template<typename backtrack_t, typename scalar_t, typename target_t, bool bounded>
    void _normal_viterbi_helper(
        const Tensor& logits,
        target_t* text,
        target_t* const ans,
        int logits_left,
        int logits_right,
        int text_left,
        int text_right) {
        
        const scalar_t mask_val = -std::numeric_limits<scalar_t>::infinity();

        auto* const logits_ptr = logits.const_data_ptr<scalar_t>();
        // 64-bit to avoid potential overflow for audio past 17.4 hours
        int64_t logits_stride = logits.stride(0);

        int max_width = text_right - text_left;

        backtrack_t backedges(logits_right - logits_left, max_width);

        int row_size = max_width + (bounded ? 4 : 2);
        scalar_t* cur_probs = new scalar_t[row_size];
        scalar_t* prev_probs;
        try {
            prev_probs = new scalar_t[row_size];
        } catch (const std::bad_alloc& e) {
            delete[] cur_probs;
            throw;
        }

        for (int i=0;i<row_size;++i) cur_probs[i] = mask_val;
        prev_probs[0] = prev_probs[1] = mask_val;
        cur_probs[2] = 0;

        text += text_left; // for easier math now

        cur_probs+=2;
        prev_probs+=2;
        const scalar_t* logits_view=logits_ptr+logits_left*logits_stride;
        for(int time=logits_left; time < logits_right; ++time, logits_view+=logits_stride) {
            std::swap(cur_probs, prev_probs);
            int left = 0, right = max_width;
            if constexpr (bounded) {
                auto window = reachable_window(time, logits_left, logits_right, max_width);
                left = window.left;
                right = window.right;
                mask_row_padding(cur_probs, left, right, mask_val);
            }

            for (int ci=left;ci<right;++ci) {
                scalar_t& val=cur_probs[ci];
                uint8_t back = 0;
                val = prev_probs[ci];
                
                if (prev_probs[ci-1] > val) val=prev_probs[ci-1], back=1;
                // text padding allows us to look back past the start of text
                if (text[ci] != text[ci-2] && prev_probs[ci-2] > val) val=prev_probs[ci-2], back=2;
                
                val += logits_view[text[ci]];
                backedges.set(time-logits_left, ci, back);     
            }
            
            // if float shift max to 0 for numerical stability on long inputs
            if constexpr (std::is_same_v<scalar_t, float> && RESCALE_MAX_FREQ!=-1) {
                if (time % RESCALE_MAX_FREQ == 0) rescale_max(cur_probs+left, right-left);
            }
        }
        text -= text_left;

        int cur = text_right-1;
        scalar_t cur_val = cur_probs[max_width-1];
        if (cur_probs[max_width-2] > cur_val) cur_val=cur_probs[max_width-2],cur=text_right-2;
        // this one is needed for hirschberg calls
        assert (text_right > 0);
        if (text[text_right-1]!=text[text_right-3] && cur_probs[max_width-3] > cur_val) cur_val=cur_probs[max_width-3],cur=text_right-3;

        cur_probs-=2;
        prev_probs-=2;

        delete[] cur_probs;
        delete[] prev_probs;

        for (int time=logits_right; --time >= logits_left; ) {
            ans[time] = cur;
            cur -= backedges.get(time-logits_left, cur-text_left);
        }
    }

    template<typename backtrack_t, typename scalar_t, typename target_t>
    void _hirschberg_helper(
        const Tensor& logits,
        target_t* text,
        target_t* const ans,
        int logits_left,
        int logits_right,
        int text_left,
        int text_right,
        int64_t soft_mem_limit) {

        if (logits_left >= logits_right) return;

        if (text_left + 1 == text_right) {
            for (int time=logits_left;time<logits_right;++time) ans[time] = text_left;
            return;
        }

        int max_width = text_right-text_left;
        if (backtrack_t::needed_size(logits_right-logits_left, max_width) <= soft_mem_limit) {
            _normal_viterbi_helper<backtrack_t, scalar_t, target_t, true>(
                logits, text, ans, logits_left, logits_right, text_left, text_right);
            return;
        }
        
        const scalar_t mask_val = -std::numeric_limits<scalar_t>::infinity();

        auto* const logits_ptr = logits.const_data_ptr<scalar_t>();
        // 64-bit to avoid potential overflow for audio past 17.4 hours
        int64_t logits_stride = logits.stride(0);

        scalar_t* cur_left_probs = new scalar_t[4+max_width];

        scalar_t* prev_probs;
        try {
            prev_probs = new scalar_t[4+max_width];
        } catch (const std::bad_alloc& e) {
            delete[] cur_left_probs;
            throw;
        }

        for (int i=0;i<max_width+4;++i) cur_left_probs[i] = mask_val;
        cur_left_probs[2] = 0;

        // for easier math now
        text += text_left;
        cur_left_probs+=2;
        prev_probs+=2;

        // split-1 is not needed, but done to make sure it matches the python impl during testing
        int split = (logits_left + logits_right-1) >> 1;

        const scalar_t* logits_view=logits_ptr+logits_left*logits_stride;
        for(int time=logits_left; time <= split; ++time, logits_view+=logits_stride) {
            std::swap(cur_left_probs, prev_probs);

            auto [left, right] = reachable_window(time, logits_left, logits_right, max_width);
            mask_row_padding(cur_left_probs, left, right, mask_val);
            for (int ci=left;ci<right;++ci) {
                scalar_t& val=cur_left_probs[ci];
                val = prev_probs[ci];

                if (prev_probs[ci-1] > val) val=prev_probs[ci-1];
                // text padding allows us to look back past the start of text
                if (text[ci] != text[ci-2] && prev_probs[ci-2] > val) val=prev_probs[ci-2];

                val += logits_view[text[ci]];

            }

            // if float shift max to 0 for numerical stability on long inputs
            if constexpr (std::is_same_v<scalar_t, float> && RESCALE_MAX_FREQ!=-1) {
                if (time % RESCALE_MAX_FREQ == 0) rescale_max(cur_left_probs+left, right-left);
            }
        }

        scalar_t* cur_right_probs;
        try {
            cur_right_probs = new scalar_t[4+max_width];
        } catch (const std::bad_alloc& e) {
            delete[] (cur_left_probs-2);
            delete[] (prev_probs-2);
            throw;
        }

        for (int i=0;i<max_width+4;++i) cur_right_probs[i] = mask_val;
        cur_right_probs+=2;
        cur_right_probs[max_width-1] = 0;

        logits_view=logits_ptr+logits_right*logits_stride;
        for (int time=logits_right;--time >= split;) {
            std::swap(cur_right_probs, prev_probs);
            logits_view-=logits_stride;

            auto [left, right] = reachable_window(time, logits_left, logits_right, max_width);
            mask_row_padding(cur_right_probs, left, right, mask_val);
            for (int ci=left;ci<right;++ci) {
                scalar_t& val=cur_right_probs[ci];
                val = prev_probs[ci];

                if (prev_probs[ci+1] > val) val=prev_probs[ci+1];
                // text padding allows us to look back past the end of text
                if (text[ci] != text[ci+2] && prev_probs[ci+2] > val) val=prev_probs[ci+2];

                val += logits_view[text[ci]];
            }

            // if float shift max to 0 for numerical stability on long inputs
            if constexpr (std::is_same_v<scalar_t, float> && RESCALE_MAX_FREQ!=-1) {
                if (time % RESCALE_MAX_FREQ == 0) rescale_max(cur_right_probs+left, right-left);
            }
        }

        assert (logits_view == logits_ptr+split*logits_stride);

        auto [left, right] = reachable_window(split, logits_left, logits_right, max_width);
        int pivot=left;
        scalar_t pivot_prob = mask_val;
        for (int ci=left;ci<right;++ci) {
            scalar_t cur = cur_left_probs[ci] + cur_right_probs[ci] - logits_view[text[ci]];
            if (cur > pivot_prob) pivot_prob = cur, pivot=ci;
        }
        pivot += text_left;

        ans[split] = pivot;
        
        delete[] (cur_left_probs-2);
        delete[] (cur_right_probs-2);
        delete[] (prev_probs-2);

        text -= text_left;

        // recurse left
        _hirschberg_helper<backtrack_t, scalar_t, target_t>(
            logits,
            text,
            ans,
            logits_left,
            split,
            text_left,
            pivot+1,
            soft_mem_limit
        );

        // recurse right
        _hirschberg_helper<backtrack_t, scalar_t, target_t>(
            logits,
            text,
            ans,
            split+1,
            logits_right,
            pivot,
            text_right,
            soft_mem_limit
        );
    }

    Tensor viterbi_cpu(
        const Tensor& log_probs,
        const Tensor& targets,
        const int32_t blank) {

        auto [text_holder, text_len, cont_log_probs, ans] =
            common_setup<DeviceType::CPU, int32_t>(log_probs, targets, blank);

        auto text = text_holder.mutable_data_ptr<int32_t>()+2;
        
        // allow double for log_prob data type
        // but I think ints can be used for all reasonable character sets and times
        auto run = [&]<typename scalar_t>() {
            _normal_viterbi_helper<bt_full_byte, scalar_t, int32_t>(
                cont_log_probs,
                text,
                ans.mutable_data_ptr<int32_t>(),
                0,
                cont_log_probs.size(0),
                0,
                text_len
            );
        };

        if (log_probs.scalar_type() == torch::headeronly::ScalarType::Double) {
            run.template operator()<double>();
        } else {
            run.template operator()<float>();
        }

        return ans;
    }

    Tensor hirschberg_viterbi_cpu(
        const Tensor& log_probs,
        const Tensor& targets,
        const int32_t blank,
        const int64_t soft_mem_limit) {

        STD_TORCH_CHECK(soft_mem_limit >= 0, "soft_mem_limit must be non-negative.");

        auto [text_holder, text_len, cont_log_probs, ans] =
            common_setup<DeviceType::CPU, int32_t>(log_probs, targets, blank);

        auto text = text_holder.mutable_data_ptr<int32_t>()+2;
            
        // allow double for log_prob data type
        // but I think ints can be used for all reasonable character sets and times
        auto run = [&]<typename scalar_t>() {
            _hirschberg_helper<bt_full_byte, scalar_t, int32_t>(
                cont_log_probs,
                text,
                ans.mutable_data_ptr<int32_t>(),
                0,
                cont_log_probs.size(0),
                0,
                text_len,
                soft_mem_limit
            );
        };

        if (log_probs.scalar_type() == torch::headeronly::ScalarType::Double) {
            run.template operator()<double>();
        } else {
            run.template operator()<float>();
        }

        return ans;
    }

}
