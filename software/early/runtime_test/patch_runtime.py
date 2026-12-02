from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source/llama.cpp-391fac164"


def patch(path, old, new):
    p = SRC / path
    s = p.read_text()
    if new in s:
        return
    assert s.count(old) == 1, (path, s.count(old))
    p.write_text(s.replace(old, new))


for name in ["rqc.cpp", "rqc.h"]:
    shutil.copyfile(ROOT / name, SRC / "ggml/src" / name)
patch(
    "ggml/src/CMakeLists.txt",
    "            ggml.cpp\n",
    "            ggml.cpp\n            rqc.cpp\n",
)
patch(
    "ggml/src/ggml-cpu/ggml-cpu.c",
    '#include "ggml-cpu-impl.h"',
    '#include "ggml-cpu-impl.h"\n#include "rqc.h"',
)
patch(
    "ggml/src/ggml-cpu/ggml-cpu.c",
    "                    vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);",
    """                    const void * weight_row = src0_row + ir0 * nb01;
                    if (ggml_rqc_is(src0)) {
                        GGML_ASSERT(num_rows_per_vec_dot == 1);
                        weight_row = ggml_rqc_row(src0, ir0 + i02*ne01 + i03*ne01*ne02);
                    }
                    vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), weight_row, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);""",
)
patch(
    "ggml/src/ggml-cpu/ops.cpp",
    '#include "ops.h"',
    '#include "ops.h"\n#include "rqc.h"',
)
patch(
    "ggml/src/ggml-cpu/ops.cpp",
    "                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),",
    "                ggml_rqc_row(src0, i01 + i11*ne01 + i12*ne01*ne02),",
)
patch(
    "src/llama-model.cpp",
    '#include "llama-model.h"',
    '#include "llama-model.h"\n#include "rqc.h"',
)
patch(
    "src/llama-model.cpp",
    "llama_model::~llama_model() {",
    "llama_model::~llama_model() {\n    for (auto & entry : tensors_by_name) ggml_rqc_free(entry.second);",
)
patch("src/llama.cpp", '#include "llama.h"', '#include "llama.h"\n#include "rqc.h"')


def append_loader():
    if "int llama_rqc_load_file(" in (SRC / "src/llama.cpp").read_text():
        return
    with (SRC / "src/llama.cpp").open("a") as f:
        f.write("""
// Research API: populate a metadata-only CPU model, then enable real state buffers.
extern "C" LLAMA_API int llama_rqc_load_file(llama_model * model, const char * path) {
    if (!model->hparams.no_alloc) return -1;
    FILE * f=fopen(path,"rb");if(!f)return -2;
    char magic[8];uint32_t count=0;
    if(fread(magic,1,8,f)!=8 || memcmp(magic,"RQROW001",8) || fread(&count,4,1,f)!=1) {fclose(f);return -3;}
    size_t loaded=0;
    for(uint32_t i=0;i<count;++i) {
        uint32_t len=0;if(fread(&len,4,1,f)!=1 || len>1024){fclose(f);return -4;}
        std::string name(len,'\\0');if(fread(name.data(),1,len,f)!=len){fclose(f);return -5;}
        ggml_tensor * t=const_cast<ggml_tensor *>(model->get_tensor(name.c_str()));
        if(t) {if(ggml_rqc_load(t,f)){fclose(f);return -6;}++loaded;}
        else {uint64_t h[4];if(fread(h,8,4,f)!=4 || _fseeki64(f,h[1]+(h[2]?4*(h[2]+1):0),SEEK_CUR)){fclose(f);return -7;}}
    }
    fclose(f);
    if(loaded!=model->tensors_by_name.size())return -8;
    model->hparams.no_alloc=false;
    return 0;
}
""")


append_loader()
patch(
    "src/CMakeLists.txt",
    "llama_add_compile_flags()",
    "llama_add_compile_flags()\ninclude_directories(${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src)",
)
print("Patched pinned runtime")
