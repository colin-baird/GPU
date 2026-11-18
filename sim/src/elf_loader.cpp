#include "gpu_sim/elf_loader.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

constexpr uint8_t ELFMAG0 = 0x7F;
constexpr uint8_t ELFMAG1 = 'E';
constexpr uint8_t ELFMAG2 = 'L';
constexpr uint8_t ELFMAG3 = 'F';
constexpr uint8_t ELFCLASS32 = 1;
constexpr uint8_t ELFDATA2LSB = 1;
constexpr uint16_t EM_RISCV = 243;
constexpr uint32_t PT_LOAD = 1;

#pragma pack(push, 1)
struct Elf32_Ehdr {
    uint8_t  e_ident[16];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint32_t e_entry;
    uint32_t e_phoff;
    uint32_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
};

struct Elf32_Phdr {
    uint32_t p_type;
    uint32_t p_offset;
    uint32_t p_vaddr;
    uint32_t p_paddr;
    uint32_t p_filesz;
    uint32_t p_memsz;
    uint32_t p_flags;
    uint32_t p_align;
};
#pragma pack(pop)

bool has_elf_magic(const std::vector<uint8_t>& data) {
    return data.size() >= 4 && data[0] == ELFMAG0 && data[1] == ELFMAG1 &&
           data[2] == ELFMAG2 && data[3] == ELFMAG3;
}

std::string to_hex(uint64_t value) {
    char buf[19];
    std::snprintf(buf, sizeof(buf), "%llx",
                  static_cast<unsigned long long>(value));
    return std::string(buf);
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        throw std::runtime_error("Cannot read file: " + path);
    }
    file.seekg(0);
    std::vector<uint8_t> data(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(data.data()), size)) {
        throw std::runtime_error("Short read from file: " + path);
    }
    return data;
}

} // anonymous namespace

namespace gpu_sim {

ProgramImage load_program_image(const std::string& path) {
    auto data = read_file(path);
    ProgramImage image;

    if (has_elf_magic(data)) {
        if (data.size() < sizeof(Elf32_Ehdr)) {
            throw std::runtime_error("ELF: truncated file header (" +
                std::to_string(data.size()) + " bytes)");
        }
        Elf32_Ehdr ehdr;
        std::memcpy(&ehdr, data.data(), sizeof(ehdr));

        if (ehdr.e_ident[4] != ELFCLASS32) {
            throw std::runtime_error("ELF: not 32-bit");
        }
        if (ehdr.e_ident[5] != ELFDATA2LSB) {
            throw std::runtime_error("ELF: not little-endian");
        }
        if (ehdr.e_machine != EM_RISCV) {
            throw std::runtime_error("ELF: not RISC-V (e_machine=" +
                std::to_string(ehdr.e_machine) + ")");
        }

        image.entry_pc = ehdr.e_entry;

        if (ehdr.e_phnum != 0 && ehdr.e_phentsize < sizeof(Elf32_Phdr)) {
            throw std::runtime_error("ELF: e_phentsize " +
                std::to_string(ehdr.e_phentsize) + " is below " +
                std::to_string(sizeof(Elf32_Phdr)));
        }
        const uint64_t table_end = static_cast<uint64_t>(ehdr.e_phoff) +
            static_cast<uint64_t>(ehdr.e_phnum) * ehdr.e_phentsize;
        if (ehdr.e_phnum != 0 && table_end > data.size()) {
            throw std::runtime_error(
                "ELF: program header table out of bounds (phoff=" +
                std::to_string(ehdr.e_phoff) + " phnum=" +
                std::to_string(ehdr.e_phnum) + " file_size=" +
                std::to_string(data.size()) + ")");
        }

        for (uint16_t i = 0; i < ehdr.e_phnum; ++i) {
            Elf32_Phdr phdr;
            const uint64_t offset = static_cast<uint64_t>(ehdr.e_phoff) +
                static_cast<uint64_t>(i) * ehdr.e_phentsize;
            std::memcpy(&phdr, data.data() + offset, sizeof(phdr));

            if (phdr.p_type != PT_LOAD) continue;
            if (phdr.p_filesz == 0) continue;

            if (phdr.p_offset > data.size() ||
                phdr.p_filesz > data.size() - phdr.p_offset) {
                throw std::runtime_error(
                    "ELF: PT_LOAD segment out of bounds (offset=" +
                    std::to_string(phdr.p_offset) + " filesz=" +
                    std::to_string(phdr.p_filesz) + " file_size=" +
                    std::to_string(data.size()) + ")");
            }

            ProgramSegment seg;
            seg.vaddr = phdr.p_vaddr;
            seg.data.resize(phdr.p_filesz);
            std::memcpy(seg.data.data(), data.data() + phdr.p_offset,
                        phdr.p_filesz);
            image.segments.push_back(std::move(seg));
        }
    } else {
        ProgramSegment seg;
        seg.vaddr = 0;
        seg.data = std::move(data);
        image.segments.push_back(std::move(seg));
        image.entry_pc = 0;
    }

    return image;
}

void load_image_into_model(FunctionalModel& model, const ProgramImage& image) {
    const uint64_t instr_mem_end = model.instruction_memory().size_bytes();
    const uint64_t data_mem_end = model.memory().size();

    for (const auto& seg : image.segments) {
        const uint64_t seg_begin = seg.vaddr;
        const uint64_t seg_end = seg_begin + seg.data.size();
        if (seg_begin < instr_mem_end) {
            // An instruction segment must fit below the instruction/data boundary and
            // start word-aligned; a clipped program fails the load rather than run.
            if (seg_end > instr_mem_end) {
                throw std::runtime_error(
                    "load_image_into_model: segment [0x" + to_hex(seg_begin) +
                    ", 0x" + to_hex(seg_end) + ") exceeds instruction memory (" +
                    std::to_string(instr_mem_end) + " bytes); increase "
                    "instruction_mem_size_bytes or relink the binary");
            }
            if (seg_begin % 4 != 0) {
                throw std::runtime_error(
                    "load_image_into_model: instruction segment vaddr 0x" +
                    to_hex(seg_begin) + " is not 4-byte aligned");
            }
            const size_t full_words = seg.data.size() / 4;
            for (size_t j = 0; j < full_words; ++j) {
                uint32_t instr;
                std::memcpy(&instr, seg.data.data() + j * 4, 4);
                model.instruction_memory().write(
                    static_cast<uint32_t>(seg.vaddr / 4 + j), instr);
            }
            // A trailing partial word is zero-padded rather than dropped.
            const size_t rem = seg.data.size() % 4;
            if (rem != 0) {
                uint32_t instr = 0;
                std::memcpy(&instr, seg.data.data() + full_words * 4, rem);
                model.instruction_memory().write(
                    static_cast<uint32_t>(seg.vaddr / 4 + full_words), instr);
            }
        } else {
            // Data-memory segment.
            if (seg_end > data_mem_end) {
                throw std::runtime_error(
                    "load_image_into_model: segment [0x" + to_hex(seg_begin) +
                    ", 0x" + to_hex(seg_end) + ") exceeds data memory (" +
                    std::to_string(data_mem_end) + " bytes); increase "
                    "external_memory_size_bytes or relink the binary");
            }
            std::memcpy(model.memory().data() + seg.vaddr,
                        seg.data.data(), seg.data.size());
        }
    }
}

uint32_t load_program(FunctionalModel& model, const std::string& path) {
    ProgramImage image = load_program_image(path);
    load_image_into_model(model, image);
    return image.entry_pc;
}

namespace {

LookupTable lookup_table_from_words(const std::vector<uint8_t>& data) {
    uint32_t num_words = static_cast<uint32_t>(data.size()) / 4;
    // A full SFU image (spec sec 2.3.3) is the table followed by the 16 descriptors at
    // [kTableWords, kImageWords), which LookupTable::write routes to descriptor state.
    if (num_words > sfu::kImageWords) {
        throw std::runtime_error(
            "load_lookup_table_image: file holds " + std::to_string(num_words) +
            " words but the SFU image is at most " +
            std::to_string(sfu::kImageWords) + " (table + 16 descriptors)");
    }

    LookupTable table(sfu::kTableWords);
    for (uint32_t i = 0; i < num_words; ++i) {
        uint32_t val;
        std::memcpy(&val, data.data() + i * 4, 4);
        table.write(i, val);
    }
    return table;
}

} // namespace

LookupTable load_lookup_table_image(const std::string& path) {
    return lookup_table_from_words(read_file(path));
}

void load_lookup_table(FunctionalModel& model, const std::string& path) {
    const std::vector<uint8_t> data = read_file(path);
    LookupTable image = lookup_table_from_words(data);
    const uint32_t num_words = static_cast<uint32_t>(data.size()) / 4;
    const uint32_t max_entries = model.lookup_table().num_entries();
    // A table region larger than the model's configured table is rejected rather than
    // truncated.
    if (num_words > max_entries && num_words <= sfu::kTableWords) {
        throw std::runtime_error(
            "load_lookup_table: file holds " + std::to_string(num_words) +
            " table entries but lookup_table_entries is " +
            std::to_string(max_entries) + "; increase lookup_table_entries");
    }

    for (uint32_t i = 0; i < num_words; ++i) {
        // LookupTable::read() covers only the segment table; the descriptor tail
        // [kTableWords, kImageWords) comes from descriptor().
        const uint32_t val = (i >= sfu::kTableWords)
            ? image.descriptor(i - sfu::kTableWords)
            : image.read(i);
        model.lookup_table().write(i, val);
    }
}

void load_data(FunctionalModel& model, const std::string& path, uint32_t base_addr) {
    auto data = read_file(path);
    uint32_t mem_size = model.memory().size();
    if (base_addr >= mem_size) {
        throw std::runtime_error("load_data: base_addr (" +
            std::to_string(base_addr) + ") >= memory size (" +
            std::to_string(mem_size) + ")");
    }
    uint32_t copy_size = static_cast<uint32_t>(data.size());
    uint32_t available = mem_size - base_addr;
    if (copy_size > available) {
        throw std::runtime_error("load_data: file \"" + path + "\" (" +
            std::to_string(copy_size) + " bytes) does not fit at base_addr " +
            std::to_string(base_addr) + " (only " + std::to_string(available) +
            " of " + std::to_string(mem_size) + " bytes available)");
    }
    std::memcpy(model.memory().data() + base_addr, data.data(), copy_size);
}

} // namespace gpu_sim
