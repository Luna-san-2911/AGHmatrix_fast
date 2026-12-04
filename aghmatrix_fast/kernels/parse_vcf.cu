// GPL-3.0-only. GPU record compaction and fused tetraploid GT decoding.
extern "C" __global__
void compact_members(const unsigned char* raw, const long long* offsets,
                     const int* sizes, unsigned char* text) {
    int member = blockIdx.x;
    long long source = (long long)member * 65536;
    long long target = offsets[member];
    for (int i = threadIdx.x; i < sizes[member]; i += blockDim.x)
        text[target + i] = raw[source + i];
}

__device__ long long lower_bound(const long long* values, long long n, long long x) {
    long long lo = 0, hi = n;
    while (lo < hi) {
        long long mid = lo + (hi - lo) / 2;
        if (values[mid] < x) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Return 0..4, -1 for a missing call, or -2 for an unsupported GT.
__device__ int decode_gt(const unsigned char* text, long long begin, long long end) {
    long long gt_end = begin;
    // Stop after 7 characters. A longer GT is outside the supported contract.
    while (gt_end < end && gt_end - begin <= 7 && text[gt_end] != ':') ++gt_end;
    long long len = gt_end - begin;
    if (len == 1 && text[begin] == '.') return -1;
    if (len != 7) return -2;
    int dosage = 0;
    bool missing = false;
    for (int j = 0; j < 7; ++j) {
        unsigned char c = text[begin + j];
        if (j & 1) { if (c != '/') return -2; }
        else if (c == '.') missing = true;
        else if (c == '1') ++dosage;
        else if (c != '0') return -2;
    }
    return missing ? -1 : dosage;
}

// One CUDA block per marker; threads cooperate on the sample reduction.
// z is row-major (marker x sample), so adjacent lanes access adjacent samples.
extern "C" __global__
void decode_center(const unsigned char* text, const long long* starts,
                   const long long* ends, const long long* tabs, long long ntabs,
                   int samples, double* z, int* errors, unsigned long long* stats) {
    int row = blockIdx.x, lane = threadIdx.x;
    __shared__ long long first, end;
    __shared__ int bad;
    __shared__ int sums[256], counts[256];
    __shared__ double mean;
    if (lane == 0) {
        bad = 0;
        long long start = starts[row];
        end = ends[row];
        if (end > start && text[end - 1] == '\r') --end;
        first = lower_bound(tabs, ntabs, start);
        long long last = lower_bound(tabs, ntabs, end);
        if (end <= start || text[start] == '#' || last - first != (long long)samples + 8) {
            bad = 1;
        } else {
            // REF / ALT must be nonempty and biallelic; ALT '.' is not a variant.
            long long ref = tabs[first + 2] + 1, refend = tabs[first + 3];
            long long alt = refend + 1, altend = tabs[first + 4];
            if (ref >= refend || alt >= altend || (altend-alt == 1 && text[alt] == '.'))
                bad = 2;
            for (long long k = ref; k < refend; ++k) if (text[k] == ',') bad = 2;
            for (long long k = alt; k < altend; ++k) if (text[k] == ',') bad = 2;
            long long fmt = tabs[first + 7] + 1, fmtend = tabs[first + 8];
            if (fmtend-fmt < 2 || text[fmt] != 'G' || text[fmt+1] != 'T' ||
                (fmtend-fmt > 2 && text[fmt+2] != ':')) bad = 3;
        }
    }
    __syncthreads();
    long long base = (long long)row * samples;
    // Snapshot the shared record error before any lane can update it.
    const int record_error = bad;
    __syncthreads();
    if (record_error) {
        if (lane == 0) errors[row] = record_error;
        for (int s = lane; s < samples; s += blockDim.x) z[base+s] = 0.0;
        return;
    }
    int local_sum = 0, local_count = 0;
    for (int s = lane; s < samples; s += blockDim.x) {
        long long begin = tabs[first + 8 + s] + 1;
        long long stop = s == samples-1 ? end : tabs[first + 9 + s];
        int d = decode_gt(text, begin, stop);
        if (d == -2) atomicExch(&bad, 4);
        if (d >= 0) { local_sum += d; ++local_count; }
        z[base+s] = (double)d;
    }
    sums[lane] = local_sum;
    counts[lane] = local_count;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
            counts[lane] += counts[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        mean = counts[0] ? (double)sums[0] / counts[0] : 0.0;
        if (bad) errors[row] = bad;
        else if (!counts[0]) atomicAdd(stats, 1ULL);
        else atomicAdd(stats + 1, (unsigned long long)(samples - counts[0]));
    }
    __syncthreads();
    for (int s = lane; s < samples; s += blockDim.x) {
        double d = z[base+s];
        z[base+s] = !bad && d >= 0.0 ? d - mean : 0.0;
    }
}
