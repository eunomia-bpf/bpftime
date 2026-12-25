#!/bin/bash

# Shared helpers for Queue and Stack demo test scripts

# Color definitions
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_dependencies() {
    print_info "Checking dependencies..."

    if ! command -v clang &>/dev/null; then
        print_error "clang is not installed"
        exit 1
    fi

    if ! command -v llvm-strip &>/dev/null; then
        print_error "llvm-strip is not installed"
        exit 1
    fi

    if [[ ! -f "../../build/syscall-server/libbpftime-syscall-server.so" ]]; then
        print_warning "bpftime server library file not found"
        print_info "Please run 'make build' in bpftime root directory first"
        exit 1
    fi

    if [[ ! -f "../../build/agent/libbpftime-agent.so" ]]; then
        print_warning "bpftime agent library file not found"
        print_info "Please run 'make build' in bpftime root directory first"
        exit 1
    fi

    print_success "Dependencies check completed"
}

build_project() {
    print_info "Building project..."

    if ! make clean; then
        print_error "Clean failed"
        exit 1
    fi

    if ! make; then
        print_error "Build failed"
        exit 1
    fi

    print_success "Build completed"
}

clean_project() {
    print_info "Cleaning project..."
    make clean
    print_success "Clean completed"
}

check_demo_build_status() {
    local prog="$1"
    if [[ ! -x "./${prog}" ]] || [[ ! -x "./target" ]]; then
        print_warning "Programs not built or incomplete"
        print_info "Building now..."
        build_project
    fi
}

run_single_demo_server_client() {
    local name="$1" prog="$2" order="$3" order_long="$4" order_desc="$5"
    print_info "=== BPF ${name} Map Demo (${order} - ${order_long}) ==="
    print_info "Starting ${name} Demo (Server-Client mode)..."
    echo

    if [[ ! -x "./${prog}" ]]; then
        print_error "${prog} program does not exist, please build first"
        exit 1
    fi

    if [[ ! -x "./target" ]]; then
        print_error "target program does not exist, please build first"
        exit 1
    fi

    print_info "Starting ${name} Server (monitor program)..."
    LD_PRELOAD=../../build/syscall-server/libbpftime-syscall-server.so "./${prog}" &
    SERVER_PID=$!

    sleep 3
    print_success "${name} Server started (PID: $SERVER_PID)"

    print_info "Starting Client (target program)..."
    LD_PRELOAD=../../build/agent/libbpftime-agent.so ./target &
    CLIENT_PID=$!

    sleep 2
    print_success "Client started (PID: $CLIENT_PID)"

    cleanup() {
        print_info "Cleaning up processes..."

        if kill -0 $CLIENT_PID 2>/dev/null; then
            kill $CLIENT_PID
            print_info "Client stopped"
        fi

        if kill -0 $SERVER_PID 2>/dev/null; then
            kill $SERVER_PID
            print_info "${name} Server stopped"
        fi

        exit 0
    }

    trap cleanup SIGINT SIGTERM

    print_info "${name} Demo is running..."
    print_info "Note: ${name} is ${order} (${order_long}), events are processed in ${order_desc}"
    print_info "Press Ctrl+C to stop demo"
    print_info "Or run 'pkill -f ${prog}' and 'pkill -f target' in another terminal to stop"
    echo

    while true; do
        if ! kill -0 $SERVER_PID 2>/dev/null; then
            print_error "${name} Server exited unexpectedly"
            break
        fi

        if ! kill -0 $CLIENT_PID 2>/dev/null; then
            print_error "Client exited unexpectedly"
            break
        fi

        sleep 5
    done

    cleanup
}

run_single_demo_manual() {
    local name="$1" prog="$2" order="$3" order_long="$4" order_desc="$5"
    print_info "${name} Demo Manual Mode - Please follow these steps:"
    echo
    print_info "Terminal 1 - Start ${name} Server (monitor program):"
    echo "  cd $(pwd)"
    echo "  LD_PRELOAD=../../build/syscall-server/libbpftime-syscall-server.so ./${prog}"
    echo
    print_info "Terminal 2 - Start Client (target program):"
    echo "  cd $(pwd)"
    echo "  LD_PRELOAD=../../build/agent/libbpftime-agent.so ./target"
    echo
    print_warning "Note: Please run Server first, then Client"
    print_info "${name} is ${order} (${order_long}), events are processed in ${order_desc}"
}

run_single_demo_bpftime_cli() {
    local name="$1" prog="$2" order="$3" order_long="$4" order_desc="$5"
    print_info "${name} Demo bpftime CLI Mode - Please follow these steps:"
    echo
    print_info "Step 1 - Load eBPF program in bpftime root directory:"
    echo "  cd ../../"
    echo "  sudo bpftime load example/queue_demo/${prog}"
    echo
    print_info "Step 2 - Run target program in another terminal:"
    echo "  cd example/queue_demo/"
    echo "  sudo bpftime start ./target"
    echo
    print_warning "Note: This mode requires sudo privileges"
    print_info "${name} is ${order} (${order_long}), events are processed in ${order_desc}"
}

show_single_demo_usage() {
    local name="$1" order="$2" order_long="$3" order_desc="$4" pop_desc="$5" other_script="$6" other_name="$7"
    echo "${name} Map Demo Dedicated Test Script"
    echo ""
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  -h, --help         Show help information"
    echo "  -b, --build        Build project only, do not run"
    echo "  -r, --run          Run ${name} demo (server-client auto mode)"
    echo "  -m, --manual       Show manual running guidance"
    echo "  -t, --bpftime-cli  Show bpftime command line tool usage"
    echo "  -c, --clean        Clean build files"
    echo ""
    echo "Default behavior: Build and run ${name} demo (server-client auto mode)"
    echo ""
    echo "${name} characteristics:"
    echo "  - ${order} (${order_long})"
    echo "  - Events are processed in ${order_desc}"
    echo "  - ${pop_desc}"
    echo ""
    echo "Other scripts:"
    echo "  ./run_demo.sh        - Comprehensive test for Queue and Stack functionality"
    echo "  ./${other_script}  - Dedicated ${other_name} functionality test"
}

run_single_demo_main() {
    local name="$1" prog="$2" order="$3" order_long="$4" order_desc="$5"
    local pop_desc="$6" other_script="$7" other_name="$8" arg="${9:-}"

    case "$arg" in
    -h | --help)
        show_single_demo_usage "$name" "$order" "$order_long" "$order_desc" "$pop_desc" "$other_script" "$other_name"
        exit 0
        ;;
    -b | --build)
        check_dependencies
        build_project
        exit 0
        ;;
    -r | --run)
        check_dependencies
        check_demo_build_status "$prog"
        run_single_demo_server_client "$name" "$prog" "$order" "$order_long" "$order_desc"
        exit 0
        ;;
    -m | --manual)
        check_dependencies
        check_demo_build_status "$prog"
        run_single_demo_manual "$name" "$prog" "$order" "$order_long" "$order_desc"
        exit 0
        ;;
    -t | --bpftime-cli)
        check_dependencies
        check_demo_build_status "$prog"
        run_single_demo_bpftime_cli "$name" "$prog" "$order" "$order_long" "$order_desc"
        exit 0
        ;;
    -c | --clean)
        clean_project
        exit 0
        ;;
    "")
        check_dependencies
        build_project
        run_single_demo_server_client "$name" "$prog" "$order" "$order_long" "$order_desc"
        ;;
    *)
        print_error "Unknown option: $arg"
        show_single_demo_usage "$name" "$order" "$order_long" "$order_desc" "$pop_desc" "$other_script" "$other_name"
        exit 1
        ;;
    esac
}
