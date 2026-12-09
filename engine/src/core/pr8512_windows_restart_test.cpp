// Fork-only CI fixture: start a separate process for each phase, with no model or GPU.
#include "strata/core/conversation_spill.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string mode = argv[1];
    const fs::path fixture = argv[2];
    const fs::path weights = fixture / "synthetic.bin";
    std::string why;
    const auto fail = [&](const char* message) {
        std::fprintf(stderr, "%s: %s (%s)\n", mode.c_str(), message, why.c_str());
        return 1;
    };
    const bool seed = mode == "seed";
    const bool resume = mode == "resume";
    if (!seed && !resume && mode != "different-scope") return 2;
    if (seed) {
        if (fs::exists(fixture)) return fail("fixture directory must be new");
        fs::create_directory(fixture);
        std::ofstream file(weights, std::ios::binary);
        file << "synthetic model bytes, no inference";
        file.close();
        if (!file) return fail("could not write synthetic input");
    }
    const auto root = fixture / "deployment-v1-win";
    if (!session_private_directory(root, why)) return fail("private directory rejected");
    SessionConfig config;
    config.deployment.emplace_back("tenant scope", mode == "different-scope" ? "test-b" : "test-a");
    SessionFileIdentity id;
    if (!session_deployment_identity({{"model", weights.string()}}, config, id, why,
                                     (root / "deployment.hashes").string()) ||
        id.manifest == SessionDigest{}) return fail("no deployment manifest");
    ConversationSpill store;
    size_t adopted = 99;
    if (!store.open(root, 64u << 20, why, nullptr, &id, &adopted) || !store.persistent())
        return fail("durable namespace did not open");
    if (adopted != (resume ? 1u : 0u)) {
        std::fprintf(stderr, "%s: adopted=%zu, expected %d\n", mode.c_str(), adopted, resume ? 1 : 0);
        return 1;
    }
    if (seed) {
        SavedConversation image;
        image.cvec = false;
        image.live.ids = {11, 12, 13};
        image.live.gdn.assign(1024, 42);
        if (!store.put(image, id, why)) return fail("snapshot did not commit");
    } else if (resume) {
        const auto hit = store.best(std::vector<int32_t>{11, 12, 13, 14}, {}, false);
        SavedConversation image;
        if (hit.tokens != 3) return fail("adopted prefix did not match the follow-up prompt");
        if (!store.take_serial(hit.serial, id, {}, image, why)) return fail("adopted snapshot did not read");
        if (image.live.ids != std::vector<int32_t>{11, 12, 13} ||
            image.live.gdn != std::vector<uint8_t>(1024, 42))
            return fail("adopted snapshot did not restore the expected token IDs and payload");
    }
    store.close();
    std::printf("%s: adopted=%zu; durable checkpoint verified\n", mode.c_str(), adopted);
    return 0;
}
