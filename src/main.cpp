#include <iostream>
#include <sstream>
#include <iomanip>
#include <string>
#include <vector>
#include <cstdlib>

#include "SBertGGML.hpp"
#include "HnswConfig.hpp"
#include "ConfigBuilder.hpp"
#include "BertIndexManager.hpp"
#include "Logger.hpp"
#include "StderrCapture.hpp"
#include "ParseArgs.hpp"
#include "SentenceStore.hpp"
#include "StandaloneIndexSessions.hpp"

#include <unistd.h>

using namespace std;
using namespace hnswlib;



static void print_help() {
    cout <<
    "Commands:\n"
    "  use <name> [--model <GGUF>] (use HIX model; choose GGUF if ambiguous)\n"
    "  append <sentence>\n"
    "  appendid <sid> <sentence>\n"
    "  ingest <file_path>\n"
    "  search <query>\n"
    "  showfull <query>\n"
    "  knn [k] <query>\n"
//    "  pknn [k] <query>\n"
    "  radius [minScore] <query>\n"
//    "  pradius [minScore] <query>\n"
    "  relative [alpha] <query>\n"
    "  adaptive [alpha] [minN] [lookahead] [gapDelta] <query>\n"
    "  epsilon [radius]\n"
    "  delete <label> [shard]\n"
    "  undelete <label> [shard]\n"
    "  delete_addr <address> [shard]\n"
    "  undelete_addr <address> [shard]\n"
    "  merge\n"
    "  flush\n"
    "  clear\n"
    "  shard_count [name]\n"
    "  reconstruct_label <label>\n"
    "  reconstruct_sid <sid>\n"
    "  set <key> <value>\n"
    "  list keys\n"
    "  show config\n"
    "  show version\n"
    "  help\n"
    "  quit\n";
}

// Unified printResults() for all search modes
template <typename ResultVec>
inline void printResults(const ResultVec &results, bool debug = false) {
    using std::cout;
    using std::endl;

#ifdef NO_COLOR 
    bool use_color = false;
#else
    bool use_color = isatty(STDOUT_FILENO);
#endif

// --- Optional ANSI terminal colors  ---
    static const char *COLOR_RESET = "\033[0m";
    static const char *COLOR_ERROR = "\033[31;1;4m";
    static const char *COLOR_SCORE = "\033[38;5;39m";  // blue
    static const char *COLOR_LABEL = "\033[38;5;208m"; // orange
    static const char *COLOR_TEXT  = "\033[38;5;250m"; // gray
    static const char *COLOR_SID   = "\033[38;5;82m";  // green

    if (!use_color)
        COLOR_RESET = COLOR_ERROR = COLOR_SCORE = COLOR_LABEL = COLOR_TEXT = COLOR_SID = "";

    if (results.empty()) {
        cout << " - " << COLOR_ERROR <<  "(no results)" << COLOR_RESET << " -" << endl;
        return;
    }

    for (const auto &r : results) {
        cout << " - [score=" << COLOR_SCORE << std::fixed << std::setprecision(6)
             << r.score << COLOR_RESET
             << ", sid=" << COLOR_SID << r.sentence_id << COLOR_RESET
             << ", label=" << COLOR_LABEL << r.label << COLOR_RESET
             << ", tokens=[" << r.token_start << "," << r.token_end << "]] ";

        cout << COLOR_TEXT << r.text << COLOR_RESET << endl;

        if (debug) {
            cout << "   file=[" << r.file_start << "," << r.file_end << "]";
            // if (r.address) cout << " addr=" << r.address;
            cout << endl;
        }
    }
}



/*

SearchResult r;
r.score = d;
r.label = label;

auto it = label_to_entry.find(label);
if (it != label_to_entry.end()) {
    r.sentence_id = it->second.sid;
    r.start_tok   = it->second.start_tok;
    r.end_tok     = it->second.end_tok;
    r.file_start  = it->second.file_start;
    r.file_end    = it->second.file_end;
} else {
    r.sentence_id = -1; // unknown
}


*/


int main(int argc, char **argv) {
    if (argc < 2) {
        cerr << "Usage: " << argv[0] << " <default-model-or-GGUF> [--debug] [--metric l2|ip|cos]\n";
        return 1;
    }
    const std::string default_model = argv[1]; // Used only for virgin indexes.
    std::string model_search_paths = "../lib:../bin:lib/:.:~/.ib/models";
    // Expand now: GGUF_PATH may itself contain multiple colon-separated dirs.
    if (const char* gguf_paths = std::getenv("GGUF_PATH"))
        model_search_paths += ":" + std::string(gguf_paths);
    // Also search alongside the command-line default model, so alternate
    // models stored in that directory can be found by their HIX identifiers.
    const auto model_directory = std::filesystem::path(default_model).parent_path();
    if (!model_directory.empty())
        model_search_paths += ":" + model_directory.string();
#ifdef __APPLE__
    model_search_paths += ":/Users/Shared/Models/gguf";
#elif defined(__linux__)
    model_search_paths += ":/opt/models/gguf";
#endif

    bool debug = false;
    std::optional<Metric> metric = std::nullopt;

    for (int i = 2; i < argc; ++i) {
        string a = argv[i];
        if (a == "--debug") debug = true;
        if (a == "--metric" && i+1 < argc) {
            metric  = string_to_metric( argv[++i] );
        }
    }

    ConfigLoader loader;
    HnswConfig cfg = loader.load(debug);
    if (metric) cfg.set_metric ( *metric );

    cfg.model_name = default_model;

    Logger::instance().setPrefix(program_name(argv[0]));
    if (cfg.debug) Logger::instance().set_level(LogLevel::DEBUG);  // Show everything

    //StderrCapture::instance().start(); // redirect stderr 

    try {
        schmate_cli::IndexSessions sessions(cfg, default_model, model_search_paths);
        std::shared_ptr<schmate_cli::IndexSession> active;
        std::string current;
        try {
            // Existing default32.hix chooses its own model. Do not silently
            // reindex it using the command-line default model.
            active = sessions.open("default32");
            current = active->index_name;
            cout << "Opened index " << current << " with GGUF "
                 << active->model_file << "\n";
        } catch (const std::exception& ex) {
            cerr << "Cannot open default32: " << ex.what() << "\n";
            // The REPL remains usable; a different 'use' may succeed.
        }

        cout << "Interactive mode. Type 'help' for commands.\n";
        print_help();

        string line;
        while (true) {
            cout << "[" << (current.empty() ? "no index" : current) << "]> ";
            if (!getline(cin, line)) break;
            if (line.empty()) continue;

            // Individual command errors must not terminate the interactive tool.
            try {
            if (line == "quit") break;
            if (line == "help") { print_help(); continue; }

            if (line == "use") {
                cerr << "Usage: use <index-name> [--model <GGUF-path>]\n";
                continue;
            }
            if (line.rfind("use ", 0) == 0) {
                auto requested = schmate_cli::parse_use_args(line.substr(4));
                if (!requested) {
                    cerr << "Usage: use <index-name> [--model <GGUF-path>]\n";
                    continue;
                }
                // Validate/open a new session before swapping. A selected
                // GGUF must still match the index model identifier and dim.
                auto next = sessions.open(requested->index_name,
                                          requested->model_file);
                active = std::move(next);
                current = active->index_name;
                cout << "Switched to index: " << current
                     << " (model=" << active->embedder->model_name()
                     << ", dim=" << active->embedder->embedding_dim()
                     << ", gguf=" << active->model_file << ")\n";
                continue;
            }

            hnswlib::HnswConfig& effective_cfg = active ? active->config : cfg;
            BertIndexManager* manager = active ? active->manager.get() : nullptr;

            if (current.empty() &&
                line != "show config" && line != "show version" &&
                line != "list keys" && line.rfind("set ", 0) != 0) {
                cerr << "No index selected. Use 'use <index-name>'.\n";
                continue;
            }

            if (line.rfind("appendid ", 0) == 0) {
                istringstream iss(line.substr(9));
                int64_t sid; if (!(iss >> sid)) { cout<<"bad sid\n"; continue; }
                string rest; getline(iss, rest);
                if (!rest.empty() && rest[0] == ' ') rest = rest.substr(1);
                manager->append(current, rest, sid);
                cout << "Appended with sid=" << sid << "\n";
                continue;
            }
	    if (line.rfind("ingest ", 0) == 0) {
		std::string path = line.substr(7);
		std::ifstream ifs(path);
		if (ifs.is_open()) {
		  cout << "Reading " << path<< std::flush;
		  int lines = 0;
		  Logger::instance().set_level(LogLevel::WARN);
		  for (std::string line; std::getline(ifs, line);) {
		    if (!line.empty()) {
		      manager->append(current, line);
		      lines++;
		      if ((lines % 5) == 0) cout << "." << std::flush ;
		    }
		  }
		  cout << ". Processed " << lines << " sentences.\n";
		  if (effective_cfg.debug) Logger::instance().set_level(LogLevel::DEBUG);  // Show everything
		} else 
		  cerr << "Cannot load '" << path << "' for reading: " << strerror(errno) << "\n";
		continue;
	    }

            if (line.rfind("append ", 0) == 0) {
                string txt = line.substr(7);
                manager->append(current, txt);
		// cout << "Appended.\n";
                continue;
            }


// -------------------------------
// search
// -------------------------------

if (line.rfind("search ", 0) == 0) {
   string txt = line.substr(7);
   auto res = active->search_manager()->search(current, txt);
   printResults(res, effective_cfg.debug);
   continue;
}

// ---- KNN ----
if (line.rfind("knn", 0) == 0) {
    auto parsed = parseCommandArgs(line.substr(4), 1);
    size_t k = effective_cfg.default_k;
    if (!parsed.args.empty()) parseInt(parsed.args[0], k);
    std::cerr << "[DEBUG] knn k=" << k << " q='" << parsed.query << "'\n";

    auto res = active->search_manager()->knn(current, parsed.query, k);

    printResults(res, effective_cfg.debug);

    continue;
}

// ---- RADIUS ----
if (line.rfind("radius", 0) == 0) {
    auto parsed = parseCommandArgs(line.substr(7), 1);
    float minScore = effective_cfg.default_radius;
    if (!parsed.args.empty()) parseFloat(parsed.args[0], minScore);
    std::cerr << "[DEBUG] radius minScore=" << minScore << " q='" << parsed.query << "'\n";

    auto res = manager->radius(current, parsed.query, minScore);
    printResults(res, effective_cfg.debug);

    continue;
}

// ---- RELATIVE ----
if (line.rfind("relative", 0) == 0) {
    auto parsed = parseCommandArgs(line.substr(9), 1);
    float alpha = effective_cfg.default_alpha;
    if (!parsed.args.empty()) parseFloat(parsed.args[0], alpha);
    std::cerr << "[DEBUG] relative alpha=" << alpha << " q='" << parsed.query << "'\n";

    auto res = manager->relative(current, parsed.query, alpha);
    printResults(res, effective_cfg.debug);
    continue;
}

// ---- ADAPTIVE ----
if (line.rfind("adaptive", 0) == 0) {
    auto parsed = parseCommandArgs(line.substr(9), 4);
    float alpha = effective_cfg.default_alpha;
    size_t minN = effective_cfg.default_minN;
    size_t lookahead = effective_cfg.default_lookahead;
    float gapDelta = effective_cfg.default_gapDelta;

    if (parsed.args.size() > 0) parseFloat(parsed.args[0], alpha);
    if (parsed.args.size() > 1) parseInt(parsed.args[1], minN);
    if (parsed.args.size() > 2) parseInt(parsed.args[2], lookahead);
    if (parsed.args.size() > 3) parseFloat(parsed.args[3], gapDelta);

    std::cerr << "[DEBUG] adaptive alpha=" << alpha
              << " minN=" << minN << " lookahead=" << lookahead
              << " gapDelta=" << gapDelta << " q='" << parsed.query << "'\n";

    auto res = manager->adaptive(current, parsed.query, alpha, minN, lookahead, gapDelta);
    printResults(res, effective_cfg.debug);

    continue;
}

// epsilon [value] <query>
if (line.rfind("epsilon", 0) == 0) {
    auto parsed = parseCommandArgs(line.substr(8), 1);
    float epsilon = 0.0f;
    if (!parsed.args.empty()) parseFloat(parsed.args[0], epsilon);
//    std::cerr << "[DEBUG] epsilon epsilon=" << epsilon << " q='" << parsed.query << "'\n";

    auto res = manager->epsilon_search(current, parsed.query, epsilon);
    printResults(res, effective_cfg.debug);

    continue;
}


        // --- New: showfull command ---
        if (line.rfind("showfull ", 0) == 0) {
            std::string q = line.substr(9);
            auto* search_manager=active->search_manager();
            auto results = search_manager->knn(current, q, effective_cfg.default_k);
            std::cout << "Results for '" << q << "' (full sentences):\n";
            for (auto &r : results) {
                std::string sentence = search_manager->get_text(current, r, true); // full sentence

                std::cout << " - [score=" << r.score
                          << " sid=" << r.sentence_id
                          << "] " << sentence << "\n\n";
            }
            continue;
        }


            if (line.rfind("delete_addr ",0)==0) {
                istringstream iss(line.substr(12));
                int64_t addr; iss>>addr;
                size_t shard=0; if (iss>>shard) {}
                manager->delete_byAddress(current, addr, shard);
                cout << "delete_addr executed\n";
                continue;
            }
            if (line.rfind("undelete_addr ",0)==0) {
                istringstream iss(line.substr(14));
                int64_t addr; iss>>addr;
                size_t shard=0; if (iss>>shard) {}
                manager->undelete_byAddress(current, addr, shard);
                cout << "undelete_addr executed\n";
                continue;
            }

            if (line.rfind("delete ",0)==0) {
                istringstream iss(line.substr(7));
                size_t label; iss>>label;
                size_t shard=0; if (iss>>shard) {}
                manager->remove(current, label, shard);
                cout << "Deleted label\n";
                continue;
            }

            if (line.rfind("undelete ",0)==0) {
                istringstream iss(line.substr(9));
                size_t label; iss>>label;
                size_t shard=0; if (iss>>shard) {}
                manager->undelete(current, label, shard);
                cout << "Undeleted\n";
                continue;
            }

            if (line == "merge") {
                manager->merge(current);
                cout << "Merged last two shards (if any).\n";
                continue;
            }
            if (line == "flush") {
                manager->flush(current);
                cout << "Flushed.\n";
                continue;
            }
           if (line == "clear") {
                manager->clear(current);
                cout << "Cleared!\n";
                continue;
            }
            if (line.rfind ("shard_count", 0) == 0) {
                istringstream iss(line.substr(11));
                string index; iss>>index;
		if (index.empty()) index = current;
                // A different index may have a different embedder.
                auto target = index == current ? active : sessions.open(index);
                cout << "Index \"" << index << "\" shard count: "
                     << target->manager->shard_count(index) << "\n";
                continue;
            }
            if (line.rfind("reconstruct_label ",0)==0) {
                size_t label = stoul(line.substr(18));
                cout << manager->reconstruct_label(current, label) << "\n";
                continue;
            }
            if (line.rfind("reconstruct_sid ",0)==0) {
                int64_t sid = stoll(line.substr(16));
                cout << manager->reconstruct_sid(current, sid) << "\n";
                continue;
            }

            if (line.rfind("set ",0)==0) {
                istringstream iss(line.substr(4));
                string key; iss>>key;
		string value; iss >> value;
                auto candidate = effective_cfg;
                if (!candidate.set(key, value)) {
                    cerr << "Unknown or invalid setting: " << key << "\n";
                    continue;
                }
                if (!candidate.validate()) {
                    cerr << "Invalid value for " << key << "\n";
                    continue;
                }
                if (active && schmate_cli::changes_index_identity(effective_cfg, candidate)) {
                    cerr << "Index/model configuration cannot be changed while an index "
                         << "is active. 'use' never rebuilds an index.\n";
                    continue;
                }
                effective_cfg = std::move(candidate);
                cout << key << "=" << value << "\n";
                continue;
	    }
		
            if (line == "show config") {
		effective_cfg.print();
                continue;
            }
	    if (line == "show version") {
		std::cout << "built: " << __TIMESTAMP__ << endl;
		continue;
	    }
	    if (line == "list keys") {
	        auto keys = effective_cfg.get_all_keys();
		for (string i: keys)
		    std::cout << "\"" <<  i << "\" ";
		std::cout << std::endl;
                continue;
            }   

            cout << "Unknown command. Type 'help'\n";
            } catch (const std::exception& ex) {
                cerr << "Error: " << ex.what() << "\n";
            }
        }

    } catch (const std::exception & ex) {
        cerr << "Fatal: " << ex.what() << endl;
        return 1;
    }

    return 0;
}


// Bridge creation for Embedded mode so NULL in standalone
std::unique_ptr<SentenceStore> SentenceStoreFactory::CreateBridgeStore(void* parent)
{
   return nullptr; 
}



