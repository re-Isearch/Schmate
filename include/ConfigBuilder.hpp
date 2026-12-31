#include "Logger.hpp"
#include "HnswConfig.hpp"
#include <filesystem>

/*
Priority order (highest to lowest):

Project config - ./myproject/config.bin (project-specific)
Index config - <physical index directory>/config.bin
Local config - ~/.ib/vector_config.bin (user preferences)
Global config - /etc/ib/vector_config.bin (system defaults)
Hardcoded defaults - In struct definition

Key features:

merge_overrides() - Only copies fields that differ from defaults
ConfigLoader - Handles the loading priority automatically
load_with_project() - Adds project-specific overrides
load_for_index() - Adds physical index-directory and project overrides

*/

// Builder pattern for easy construction
class HnswConfigBuilder {
private:
    hnswlib::HnswConfig cfg;

public:
    HnswConfigBuilder& with_insertion_policy(InsertionPolicy p) { cfg.insertion_policy = p; return *this; }
    HnswConfigBuilder& with_cache_size(size_t n) { cfg.cache_size = n; return *this; }
    HnswConfigBuilder& with_max_elements(size_t n) { cfg.max_elements = n; return *this; }
    HnswConfigBuilder& with_M(size_t m) { cfg.M = m; return *this; }
    HnswConfigBuilder& with_ef_construction(size_t ef) { cfg.ef_construction = ef; return *this; }
    HnswConfigBuilder& with_ef_search(size_t ef) { cfg.ef_search = ef; return *this; }
    HnswConfigBuilder& with_metric(hnswlib::Metric m) { cfg.set_metric (m); return *this; }
    HnswConfigBuilder& with_search_mode(hnswlib::SearchModes m) { cfg.default_search_mode = m; return *this; }
    HnswConfigBuilder& with_debug(bool d) { cfg.debug = d; return *this; }
    HnswConfigBuilder& with_normalize_embeddings(bool n) { cfg.normalize_embeddings = n; return *this; }
    HnswConfigBuilder& with_default_k(size_t k) { cfg.default_k = k; return *this; }
    HnswConfigBuilder& with_epsilon(float e) { cfg.default_epsilon = e; return *this; }
    HnswConfigBuilder& with_epsilonL2(float e) { cfg.default_epsilonL2 = e; return *this; }
    HnswConfigBuilder& with_epsilonIP(float e) { cfg.default_epsilonIP = e; return *this; }

    HnswConfigBuilder& with_flush_threshold(int t) { cfg.flush_threshold = t; return *this; }
    
    hnswlib::HnswConfig build() {
        if (!cfg.validate()) {
            throw std::runtime_error("Invalid configuration");
        }
        return cfg;
    }
};

// Configuration loader with global defaults and local overrides
class ConfigLoader {
private:
    std::string global_config_path;
    std::string local_config_path;
    
public:
    ConfigLoader(const std::string& global_path = "/etc/ib/vector_config.bin",
                 const std::string& local_path = "~/.ib/vector_config.bin")
        : global_config_path(global_path)
        , local_config_path(expand_home(local_path))
    {}
    
    // Load configuration with priority: local > global > hardcoded defaults
    hnswlib::HnswConfig load(bool enable_debug = false) const {
        hnswlib::HnswConfig cfg;  // Start with hardcoded defaults
        if (enable_debug) cfg.debug = true;
        hnswlib::HnswConfig defaults = cfg;  // Save for comparison
        
        // A canonical default wins over its legacy spelling at the same
        // level. Explicit custom paths retain their original semantics.
        const auto global=legacy_default(global_config_path,
            "/etc/ib/vector_config.bin","/etc/ib/hnsw_config.bin");
        const auto local=legacy_default(local_config_path,
            expand_home("~/.ib/vector_config.bin"),expand_home("~/.ib/hnsw_config.bin"));
        // Load global config (if exists)
        if (cfg.load_from_file(global)) {
            if (cfg.debug) LOG_DEBUG_S() << "Loaded global config from " << global;
            defaults = cfg;  // Update defaults to global config
        } else {
            if (cfg.debug) LOG_DEBUG_S() << "No global config found, using pre-set defaults";
        }
        
        // Load local config and override (if exists)
        hnswlib::HnswConfig local_cfg = cfg;  // Start with current config
        if (local_cfg.load_from_file(local)) {
            if (local_cfg.debug) LOG_DEBUG_S() << "Loaded local config from " << local;
            cfg.merge_overrides(local_cfg, defaults);
            if (cfg.debug) LOG_DEBUG_S()  << "Applied local overrides";
        } else {
            if (cfg.debug) LOG_DEBUG_S() << "No local config found";
        }
        
        return cfg;
    }
    
    // Load from specific project directory (without an index context).
    hnswlib::HnswConfig load_with_project(const std::string& project_dir) const {
        auto cfg = load();
        apply_directory_config(cfg, project_dir, "project");
        return cfg;
    }

    // Use the physical database stem, not a logical/virtual database name.
    // All field sidecars for a physical database share this directory.
    hnswlib::HnswConfig load_for_index(const std::string& index_stem,
                                     const std::string& project_dir = {}) const {
        auto cfg = load();
        if (!index_stem.empty()) {
            auto dir = std::filesystem::path(index_stem).parent_path();
            if (dir.empty()) dir = ".";
            apply_directory_config(cfg, dir.string(), "index");
        }
        apply_directory_config(cfg, project_dir, "project");
        return cfg;
    }

    // Save as global default
    bool save_global(const hnswlib::HnswConfig& cfg) const {
        return cfg.save_to_file(global_config_path);
    }
    
    // Save as local override
    bool save_local(const hnswlib::HnswConfig& cfg) const {
        return cfg.save_to_file(local_config_path);
    }
    
private:
    static void apply_directory_config(hnswlib::HnswConfig& cfg,
                                       const std::string& dir,
                                       const char* level) {
        // An unspecified directory must not accidentally read /config.bin.
        if (dir.empty()) return;
        const auto path = (std::filesystem::path(dir) / "config.bin").string();
        auto candidate = cfg;
        if (candidate.load_from_file(path)) {
            const auto base = cfg;
            cfg.merge_overrides(candidate, base);
            if (cfg.debug) LOG_DEBUG_S() << "Applied " << level << " config from " << path;
        }
    }

    static std::string legacy_default(const std::string& path,
                                      const std::string& canonical,
                                      const std::string& legacy) {
        if (path==canonical &&
            std::filesystem::symlink_status(path).type()==std::filesystem::file_type::not_found)
            return legacy;
        return path;
    }
    static std::string expand_home(const std::string& path) {
        if (path.empty() || path[0] != '~') {
            return path;
        }
        const char* home = getenv("HOME");
        if (!home) home = getenv("USERPROFILE");  // Windows
        if (!home) return path;
        return std::string(home) + path.substr(1);
    }
};

/*
 * CONFIGURATION LOADING SYSTEM:
 * 
 * Priority order (highest to lowest):
 * 1. Project-specific config (./myproject/config.bin)
 * 2. Physical index-directory config (config.bin)
 * 3. Local user config (~/.ib/vector_config.bin)
 * 4. Global system config (/etc/ib/vector_config.bin)
 * 5. Hardcoded defaults (in struct definition)
 * 
 * USAGE:
 * 
 * // Simple loading (global + local)
 * ConfigLoader loader;
 * HnswConfig cfg = loader.load();
 * 
 * // With project-specific overrides
 * HnswConfig cfg = loader.load_with_project("./myproject");
 * 
 * // With a physical index stem and optional explicit project
 * HnswConfig cfg = loader.load_for_index("/tmp/JUNK/JUNK", "./myproject");
 *
 * // Save configurations
 * loader.save_global(cfg);   // Save as global defaults
 * loader.save_local(cfg);    // Save as local overrides
 * 
 * // Custom paths
 * ConfigLoader loader("/opt/app/config.bin", "~/.myapp/config.bin");
 * 
 * MERGE BEHAVIOR:
 * 
 * merge_overrides() only copies fields that differ from defaults
 * This allows:
 * - Global config sets: max_elements=10000, M=16
 * - Local config only sets: max_elements=50000
 * - Result: max_elements=50000, M=16
 * 
 * EXAMPLE WORKFLOW:
 * 
 * 1. System admin creates /etc/ib/vector_config.bin with organization defaults
 * 2. User creates ~/.ib/vector_config.bin with personal preferences
 * 3. Project creates ./config.bin with project-specific settings
 * 4. Application loads: project > index directory > user > system > hardcoded
 * 
 * FILE LOCATIONS:
 * 
 * Global:  /etc/ib/vector_config.bin (system-wide)
 * Local:   ~/.ib/vector_config.bin (user-specific)
 * Index:   <physical index directory>/config.bin
 * Project: ./config.bin or ./myproject/config.bin (project-specific)
 * 
 * FEATURES:
 * 
 * 1. Validation:
 *    - validate() checks all parameters
 *    - Called after loading
 * 
 * 2. Helper methods:
 *    - get_epsilon(): Returns appropriate epsilon for current metric
 *    - get_max_candidates(): Applies cap if set
 *    - get_merge_threads(): Auto-detects if set to 0
 * 
 * 3. Serialization:
 *    - Binary save/load for persistence
 *    - Version marker for future compatibility
 * 
 * 4. Builder pattern:
 *    - Fluent interface for construction
 *    - Validates at build() time
 * 
 * 5. String conversions:
 *    - Parse from config files
 *    - Display in logs
 * 
 * 6. Four-level override system:
 *    - Global defaults
 *    - Local user overrides
 *    - Physical index-directory overrides
 *    - Project-specific overrides
 */


/*


Example workflow:

Admin sets max_elements=10000 in global config
User sets max_elements=50000 in local config (overrides global)
Project sets metric=Cosine in project config
Final config: max_elements=50000, metric=Cosine, rest from global/defaults

The system intelligently merges only the changed values, so you don't need to duplicate all settings in each config file!



// Load global + local
ConfigLoader loader;
HnswConfig cfg = loader.load();

// With project-specific
HnswConfig cfg = loader.load_with_project("./myproject");

// Save configurations
loader.save_global(cfg);  // System-wide defaults
loader.save_local(cfg);   // User overrides

*/
